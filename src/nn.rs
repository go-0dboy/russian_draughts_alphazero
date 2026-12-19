//! Compact AlphaZero-style neural backend with exact legal-move scoring.
//!
//! The first production contract intentionally avoids a fixed `from -> to`
//! action space. The trunk is a small residual CNN and the policy head scores
//! each fully generated `Move(u64)`, including its captured-piece mask.

use std::io::Read;

use crate::dataset::{MOVE_LAYOUT_VERSION, NETWORK_INPUT_SCHEMA_VERSION};
use crate::game::PositionKey;
use crate::mcts::{
    BatchEvaluationRequest, BatchEvaluator, CacheEpoch, EvaluationError, EvaluationState, Wdl,
    NETWORK_HISTORY,
};
use crate::{coordinates, Move, Side};

pub const NN_MODEL_MAGIC: [u8; 8] = *b"RDZNN001";
pub const NN_MODEL_FORMAT_VERSION: u16 = 2;
pub const NN_MODEL_HEADER_SIZE: u16 = 64;
pub const NN_ARCHITECTURE_ID: u16 = 2;

pub const NN_BOARD: usize = 8;
pub const NN_CELLS: usize = NN_BOARD * NN_BOARD;
pub const NN_INPUT_PLANES: usize = 41;
pub const NN_CHANNELS: usize = 64;
pub const NN_RESIDUAL_BLOCKS: usize = 6;
pub const NN_VALUE_HIDDEN: usize = 64;
pub const NN_POLICY_HIDDEN: usize = 64;
const PLAYABLE_MASK_PLANE: usize = 32;
const SCALAR_BASE: usize = 33;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelHeader {
    pub architecture: Architecture,
    pub model_family: u64,
    pub model_version: u64,
    pub weights_crc32: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelError {
    Io,
    InvalidMagic,
    UnsupportedVersion,
    ArchitectureMismatch,
    CapacityExceeded,
    ProtocolMismatch,
    ModelIdentityMismatch,
    ChecksumMismatch,
    NonFiniteWeight,
}

#[derive(Clone, Copy)]
struct Crc32(u32);
impl Crc32 {
    const fn new() -> Self {
        Self(0xFFFF_FFFF)
    }
    fn update(&mut self, bytes: &[u8]) {
        let mut crc = self.0;
        let mut i = 0usize;
        while i < bytes.len() {
            crc ^= bytes[i] as u32;
            let mut bit = 0;
            while bit < 8 {
                let mask = 0u32.wrapping_sub(crc & 1);
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                bit += 1;
            }
            i += 1;
        }
        self.0 = crc;
    }
    const fn finish(self) -> u32 {
        !self.0
    }
}

#[inline]
fn take_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}
#[inline]
fn take_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}
#[inline]
fn take_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3], bytes[at + 4], bytes[at + 5],
        bytes[at + 6], bytes[at + 7],
    ])
}

/// Load a validated RDNN model into caller-owned contiguous f32 storage.
pub fn load_model<R: Read>(
    reader: &mut R,
    weights: &mut [f32],
) -> Result<ModelHeader, ModelError> {
    let mut header = [0u8; NN_MODEL_HEADER_SIZE as usize];
    reader.read_exact(&mut header).map_err(|_| ModelError::Io)?;
    if &header[0..8] != NN_MODEL_MAGIC.as_slice() {
        return Err(ModelError::InvalidMagic);
    }
    let version = take_u16(&header, 8);
    if version != 1 && version != NN_MODEL_FORMAT_VERSION {
        return Err(ModelError::UnsupportedVersion);
    }
    let architecture = Architecture::parse(&header)?;
    let count = architecture.weights();
    if weights.len() < count {
        return Err(ModelError::CapacityExceeded);
    }
    if take_u16(&header, 10) != NN_MODEL_HEADER_SIZE
        || take_u16(&header, 12) != NN_ARCHITECTURE_ID
        || take_u16(&header, 14) as usize != NN_INPUT_PLANES
        || take_u16(&header, 20) as usize != NN_VALUE_HIDDEN
        || take_u16(&header, 22) as usize != NN_POLICY_HIDDEN
        || take_u16(&header, 24) as usize != 4 * architecture.channels() + 104
        || take_u32(&header, 28) as usize != count
        || take_u32(&header, 52) != NETWORK_INPUT_SCHEMA_VERSION
        || take_u32(&header, 56) != MOVE_LAYOUT_VERSION
    {
        return Err(ModelError::ArchitectureMismatch);
    }
    let model_family = take_u64(&header, 32);
    let model_version = take_u64(&header, 40);
    let expected_crc = take_u32(&header, 48);
    let mut crc = Crc32::new();
    let mut i = 0usize;
    while i < count {
        let mut b = [0u8; 4];
        reader.read_exact(&mut b).map_err(|_| ModelError::Io)?;
        crc.update(&b);
        let value = f32::from_bits(u32::from_le_bytes(b));
        if !value.is_finite() {
            return Err(ModelError::NonFiniteWeight);
        }
        weights[i] = value;
        i += 1;
    }
    let actual_crc = crc.finish();
    if actual_crc != expected_crc {
        return Err(ModelError::ChecksumMismatch);
    }
    Ok(ModelHeader {
        architecture,
        model_family,
        model_version,
        weights_crc32: actual_crc,
    })
}

#[inline(always)]
const fn canonical_square(sq: u8, side: Side) -> u8 {
    match side {
        Side::White => sq,
        Side::Black => 31 - sq,
    }
}

#[inline(always)]
fn cell_of_square(sq: u8) -> usize {
    let (file, rank) = coordinates(sq).expect("internal square must be valid");
    rank as usize * 8 + file as usize
}

#[inline(always)]
fn side_relative(code: u8, current: Side) -> f32 {
    match code {
        0 => 0.0,
        1 => if current == Side::White { 1.0 } else { -1.0 },
        2 => if current == Side::Black { 1.0 } else { -1.0 },
        _ => 0.0,
    }
}

fn fill_plane(input: &mut [f32; NN_INPUT_PLANES * NN_CELLS], plane: usize, value: f32) {
    let start = plane * NN_CELLS;
    let mut i = 0usize;
    while i < NN_CELLS {
        input[start + i] = value;
        i += 1;
    }
}

/// Eight scalar planes, kept identical for dense and compact IPC.
#[inline]
fn state_scalars(state: &EvaluationState, current_side: Side) -> [f32; 8] {
    [
        (state.current_repetitions as f32 / 3.0).min(1.0),
        (state.reversible_len as f32 / 128.0).min(1.0),
        (state.material_unchanged_plies as f32 / 60.0).min(1.0),
        (state.king_only_plies as f32 / 25.0).min(1.0),
        (state.three_vs_one_moves as f32 / 15.0).min(1.0),
        (state.big_road_chase_moves as f32 / 5.0).min(1.0),
        side_relative(state.three_vs_one_side, current_side),
        side_relative(state.big_road_chaser, current_side),
    ]
}

/// AZG2 state payload: 32 canonical bitboards (8 histories x 4 piece
/// types), then 8 exact FP32 scalar values. The playable mask is implicit.
/// All fields are little-endian; no Rust struct layout on the wire.
pub const COMPACT_STATE_BYTES: usize = 160;

pub fn encode_compact_state(state: &EvaluationState, out: &mut [u8; COMPACT_STATE_BYTES]) {
    out.fill(0);
    let current = state.position().side_to_move;
    for h in 0..usize::from(state.history_len).min(NETWORK_HISTORY) {
        let pos = state.history[h].to_position();
        let (ours, theirs) = if current == Side::White {
            (pos.white, pos.black)
        } else {
            (pos.black, pos.white)
        };
        let boards = [ours & !pos.kings, ours & pos.kings,
                      theirs & !pos.kings, theirs & pos.kings];
        for (kind, bits) in boards.into_iter().enumerate() {
            let canonical = if current == Side::White { bits } else { bits.reverse_bits() };
            let offset = (h * 4 + kind) * 4;
            out[offset..offset+4].copy_from_slice(&canonical.to_le_bytes());
        }
    }
    for (i, scalar) in state_scalars(state, current).into_iter().enumerate() {
        let offset = 128 + i * 4;
        out[offset..offset+4].copy_from_slice(&scalar.to_le_bytes());
    }
}

/// Canonical NN tensor: current player always moves "up" the board. History
/// planes keep the current player's pieces as `self` in every historical frame.
pub fn encode_state(
    state: &EvaluationState,
    out: &mut [f32; NN_INPUT_PLANES * NN_CELLS],
) {
    out.fill(0.0);
    let current_side = state.position().side_to_move;
    let mut h = 0usize;
    while h < state.history_len.min(NETWORK_HISTORY as u8) as usize {
        let pos = state.history[h].to_position();
        let (self_bits, opp_bits) = match current_side {
            Side::White => (pos.white, pos.black),
            Side::Black => (pos.black, pos.white),
        };
        let self_men = self_bits & !pos.kings;
        let self_kings = self_bits & pos.kings;
        let opp_men = opp_bits & !pos.kings;
        let opp_kings = opp_bits & pos.kings;
        let boards = [self_men, self_kings, opp_men, opp_kings];
        let mut kind = 0usize;
        while kind < 4 {
            let mut bits = boards[kind];
            while bits != 0 {
                let sq = bits.trailing_zeros() as u8;
                bits &= bits - 1;
                let csq = canonical_square(sq, current_side);
                out[(h * 4 + kind) * NN_CELLS + cell_of_square(csq)] = 1.0;
            }
            kind += 1;
        }
        h += 1;
    }

    let mut sq = 0u8;
    while sq < 32 {
        out[PLAYABLE_MASK_PLANE * NN_CELLS + cell_of_square(sq)] = 1.0;
        sq += 1;
    }

    let scalars = state_scalars(state, current_side);
    let mut i = 0usize;
    while i < scalars.len() {
        fill_plane(out, SCALAR_BASE + i, scalars[i]);
        i += 1;
    }
}

#[inline(always)]
fn relu(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

/// Number of positions evaluated together by the optimized CPU trunk. Eight
/// maps exactly to one AVX2 register and two AArch64 NEON registers. Requests
/// larger than this are processed in deterministic chunks.
pub const NN_CPU_BATCH: usize = 8;
const INPUT_FEATURES: usize = NN_INPUT_PLANES * NN_CELLS;
// Valid destination ranges for a zero-padded 3x3 convolution. Hoisting
// border handling out of the 8x8 cell loop removes two bounds branches from
// every multiply-add while preserving the exact accumulation order.
const CONV3_START: [usize; 3] = [1, 0, 0];
const CONV3_END: [usize; 3] = [8, 8, 7];

/// CPU execution path. `Scalar` is the numerical reference and works on every
/// target. SIMD backends vectorize *across positions in a neural batch*, so the
/// model weights and tensor layout remain identical on ARM and x86.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuBackendKind {
    Scalar,
    Neon,
    Avx2,
}

impl CpuBackendKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Neon => "neon",
            Self::Avx2 => "avx2",
        }
    }

    pub fn is_available(self) -> bool {
        match self {
            Self::Scalar => true,
            Self::Neon => neon_available(),
            Self::Avx2 => avx2_available(),
        }
    }
}

#[inline]
fn neon_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // Advanced SIMD/NEON is part of the AArch64 baseline used by Android,
        // Apple Silicon and standard ARM64 Rust targets.
        true
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

#[inline]
fn avx2_available() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

pub fn best_cpu_backend() -> CpuBackendKind {
    if avx2_available() {
        CpuBackendKind::Avx2
    } else if neon_available() {
        CpuBackendKind::Neon
    } else {
        CpuBackendKind::Scalar
    }
}

#[inline(always)]
fn lane_fill_scalar(dst: &mut [f32], value: f32, active: usize) {
    let mut i = 0usize;
    while i < active {
        dst[i] = value;
        i += 1;
    }
}

#[inline(always)]
fn lane_add_scaled_scalar(dst: &mut [f32], src: &[f32], weight: f32, active: usize) {
    let mut i = 0usize;
    while i < active {
        dst[i] += src[i] * weight;
        i += 1;
    }
}

#[inline(always)]
fn lane_relu_scalar(dst: &mut [f32], active: usize) {
    let mut i = 0usize;
    while i < active {
        dst[i] = relu(dst[i]);
        i += 1;
    }
}

#[inline(always)]
fn lane_residual_relu_scalar(dst: &mut [f32], skip: &[f32], active: usize) {
    let mut i = 0usize;
    while i < active {
        dst[i] = relu(dst[i] + skip[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
#[allow(unsafe_code)]
unsafe fn lane_fill_neon(dst: *mut f32, value: f32, active: usize) {
    use std::arch::aarch64::*;
    let v = vdupq_n_f32(value);
    vst1q_f32(dst, v);
    if active > 4 {
        vst1q_f32(dst.add(4), v);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
#[allow(unsafe_code)]
unsafe fn lane_add_scaled_neon(dst: *mut f32, src: *const f32, weight: f32, active: usize) {
    use std::arch::aarch64::*;
    let w = vdupq_n_f32(weight);
    let d0 = vld1q_f32(dst);
    let s0 = vld1q_f32(src);
    vst1q_f32(dst, vaddq_f32(d0, vmulq_f32(s0, w)));
    if active > 4 {
        let d1 = vld1q_f32(dst.add(4));
        let s1 = vld1q_f32(src.add(4));
        vst1q_f32(dst.add(4), vaddq_f32(d1, vmulq_f32(s1, w)));
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
#[allow(unsafe_code)]
unsafe fn lane_relu_neon(dst: *mut f32, active: usize) {
    use std::arch::aarch64::*;
    let z = vdupq_n_f32(0.0);
    let d0 = vmaxq_f32(vld1q_f32(dst), z);
    vst1q_f32(dst, d0);
    if active > 4 {
        let d1 = vmaxq_f32(vld1q_f32(dst.add(4)), z);
        vst1q_f32(dst.add(4), d1);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
#[allow(unsafe_code)]
unsafe fn lane_residual_relu_neon(dst: *mut f32, skip: *const f32, active: usize) {
    use std::arch::aarch64::*;
    let z = vdupq_n_f32(0.0);
    let d0 = vaddq_f32(vld1q_f32(dst), vld1q_f32(skip));
    vst1q_f32(dst, vmaxq_f32(d0, z));
    if active > 4 {
        let d1 = vaddq_f32(vld1q_f32(dst.add(4)), vld1q_f32(skip.add(4)));
        vst1q_f32(dst.add(4), vmaxq_f32(d1, z));
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_code)]
unsafe fn lane_fill_avx2(dst: *mut f32, value: f32, _active: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    _mm256_storeu_ps(dst, _mm256_set1_ps(value));
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_code)]
unsafe fn lane_add_scaled_avx2(dst: *mut f32, src: *const f32, weight: f32, _active: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let d = _mm256_loadu_ps(dst);
    let s = _mm256_loadu_ps(src);
    let w = _mm256_set1_ps(weight);
    _mm256_storeu_ps(dst, _mm256_add_ps(d, _mm256_mul_ps(s, w)));
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_code)]
unsafe fn lane_relu_avx2(dst: *mut f32, _active: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let d = _mm256_loadu_ps(dst);
    _mm256_storeu_ps(dst, _mm256_max_ps(d, _mm256_setzero_ps()));
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_code)]
unsafe fn lane_residual_relu_avx2(dst: *mut f32, skip: *const f32, _active: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let d = _mm256_add_ps(_mm256_loadu_ps(dst), _mm256_loadu_ps(skip));
    _mm256_storeu_ps(dst, _mm256_max_ps(d, _mm256_setzero_ps()));
}

#[inline(always)]
#[allow(unsafe_code)]
fn lane_fill(backend: CpuBackendKind, dst: &mut [f32], value: f32, active: usize) {
    debug_assert!(dst.len() >= NN_CPU_BATCH);
    match backend {
        CpuBackendKind::Scalar => lane_fill_scalar(dst, value, active),
        CpuBackendKind::Neon => {
            #[cfg(target_arch = "aarch64")]
            unsafe { lane_fill_neon(dst.as_mut_ptr(), value, active); }
            #[cfg(not(target_arch = "aarch64"))]
            lane_fill_scalar(dst, value, active);
        }
        CpuBackendKind::Avx2 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe { lane_fill_avx2(dst.as_mut_ptr(), value, active); }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            lane_fill_scalar(dst, value, active);
        }
    }
}

#[inline(always)]
#[allow(unsafe_code)]
fn lane_add_scaled(backend: CpuBackendKind, dst: &mut [f32], src: &[f32], weight: f32, active: usize) {
    debug_assert!(dst.len() >= NN_CPU_BATCH && src.len() >= NN_CPU_BATCH);
    match backend {
        CpuBackendKind::Scalar => lane_add_scaled_scalar(dst, src, weight, active),
        CpuBackendKind::Neon => {
            #[cfg(target_arch = "aarch64")]
            unsafe { lane_add_scaled_neon(dst.as_mut_ptr(), src.as_ptr(), weight, active); }
            #[cfg(not(target_arch = "aarch64"))]
            lane_add_scaled_scalar(dst, src, weight, active);
        }
        CpuBackendKind::Avx2 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe { lane_add_scaled_avx2(dst.as_mut_ptr(), src.as_ptr(), weight, active); }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            lane_add_scaled_scalar(dst, src, weight, active);
        }
    }
}

#[inline(always)]
#[allow(unsafe_code)]
fn lane_relu(backend: CpuBackendKind, dst: &mut [f32], active: usize) {
    match backend {
        CpuBackendKind::Scalar => lane_relu_scalar(dst, active),
        CpuBackendKind::Neon => {
            #[cfg(target_arch = "aarch64")]
            unsafe { lane_relu_neon(dst.as_mut_ptr(), active); }
            #[cfg(not(target_arch = "aarch64"))]
            lane_relu_scalar(dst, active);
        }
        CpuBackendKind::Avx2 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe { lane_relu_avx2(dst.as_mut_ptr(), active); }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            lane_relu_scalar(dst, active);
        }
    }
}

#[inline(always)]
#[allow(unsafe_code)]
fn lane_residual_relu(backend: CpuBackendKind, dst: &mut [f32], skip: &[f32], active: usize) {
    match backend {
        CpuBackendKind::Scalar => lane_residual_relu_scalar(dst, skip, active),
        CpuBackendKind::Neon => {
            #[cfg(target_arch = "aarch64")]
            unsafe { lane_residual_relu_neon(dst.as_mut_ptr(), skip.as_ptr(), active); }
            #[cfg(not(target_arch = "aarch64"))]
            lane_residual_relu_scalar(dst, skip, active);
        }
        CpuBackendKind::Avx2 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe { lane_residual_relu_avx2(dst.as_mut_ptr(), skip.as_ptr(), active); }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            lane_residual_relu_scalar(dst, skip, active);
        }
    }
}

/// Encode one state into a structure-of-arrays tensor. Every scalar feature is
/// followed by eight batch lanes. SIMD kernels therefore load eight independent
/// positions with one instruction and never mix information between games.
fn encode_state_lane(
    state: &EvaluationState,
    lane: usize,
    out: &mut [f32; INPUT_FEATURES * NN_CPU_BATCH],
) {
    let mut feature = 0usize;
    while feature < INPUT_FEATURES {
        out[feature * NN_CPU_BATCH + lane] = 0.0;
        feature += 1;
    }

    let current_side = state.position().side_to_move;
    let mut h = 0usize;
    while h < state.history_len.min(NETWORK_HISTORY as u8) as usize {
        let pos = state.history[h].to_position();
        let (self_bits, opp_bits) = match current_side {
            Side::White => (pos.white, pos.black),
            Side::Black => (pos.black, pos.white),
        };
        let boards = [
            self_bits & !pos.kings,
            self_bits & pos.kings,
            opp_bits & !pos.kings,
            opp_bits & pos.kings,
        ];
        let mut kind = 0usize;
        while kind < 4 {
            let mut bits = boards[kind];
            while bits != 0 {
                let sq = bits.trailing_zeros() as u8;
                bits &= bits - 1;
                let csq = canonical_square(sq, current_side);
                let index = (h * 4 + kind) * NN_CELLS + cell_of_square(csq);
                out[index * NN_CPU_BATCH + lane] = 1.0;
            }
            kind += 1;
        }
        h += 1;
    }

    let mut sq = 0u8;
    while sq < 32 {
        let index = PLAYABLE_MASK_PLANE * NN_CELLS + cell_of_square(sq);
        out[index * NN_CPU_BATCH + lane] = 1.0;
        sq += 1;
    }

    let scalars = [
        (state.current_repetitions as f32 / 3.0).min(1.0),
        (state.reversible_len as f32 / 128.0).min(1.0),
        (state.material_unchanged_plies as f32 / 60.0).min(1.0),
        (state.king_only_plies as f32 / 25.0).min(1.0),
        (state.three_vs_one_moves as f32 / 15.0).min(1.0),
        (state.big_road_chase_moves as f32 / 5.0).min(1.0),
        side_relative(state.three_vs_one_side, current_side),
        side_relative(state.big_road_chaser, current_side),
    ];
    let mut s = 0usize;
    while s < scalars.len() {
        let base = (SCALAR_BASE + s) * NN_CELLS;
        let mut cell = 0usize;
        while cell < NN_CELLS {
            out[(base + cell) * NN_CPU_BATCH + lane] = scalars[s];
            cell += 1;
        }
        s += 1;
    }
}

fn conv3x3_batch_generic(
    backend: CpuBackendKind,
    input: &[f32],
    in_channels: usize,
    output: &mut [f32],
    out_channels: usize,
    weights: &[f32],
    bias: &[f32],
    apply_relu: bool,
    residual: Option<&[f32]>,
    active: usize,
    out_channel_step: usize,
) {
    debug_assert!(out_channel_step == 1 || (out_channel_step == 2 && out_channels % 2 == 0));
    let mut oc = 0usize;
    while oc < out_channels {
        let mut cell = 0usize;
        while cell < NN_CELLS {
            let out_index = (oc * NN_CELLS + cell) * NN_CPU_BATCH;
            lane_fill(backend, &mut output[out_index..out_index + NN_CPU_BATCH], bias[oc], active);
            cell += 1;
        }
        oc += out_channel_step;
    }

    oc = 0;
    while oc < out_channels {
        let mut ic = 0usize;
        while ic < in_channels {
            let mut ky = 0usize;
            while ky < 3 {
                let mut kx = 0usize;
                while kx < 3 {
                    let w = weights[(((oc * in_channels + ic) * 3 + ky) * 3) + kx];
                    let mut y = CONV3_START[ky];
                    while y < CONV3_END[ky] {
                        let iy = y + ky - 1;
                        let mut x = CONV3_START[kx];
                        while x < CONV3_END[kx] {
                            let ix = x + kx - 1;
                            let src_index = (ic * NN_CELLS + iy * 8 + ix) * NN_CPU_BATCH;
                            let dst_index = (oc * NN_CELLS + y * 8 + x) * NN_CPU_BATCH;
                            lane_add_scaled(
                                backend,
                                &mut output[dst_index..dst_index + NN_CPU_BATCH],
                                &input[src_index..src_index + NN_CPU_BATCH],
                                w,
                                active,
                            );
                            x += 1;
                        }
                        y += 1;
                    }
                    kx += 1;
                }
                ky += 1;
            }
            ic += 1;
        }
        oc += out_channel_step;
    }

    if let Some(skip) = residual {
        debug_assert!(skip.len() >= out_channels * NN_CELLS * NN_CPU_BATCH);
        let mut oc = 0usize;
        while oc < out_channels {
            let mut cell = 0usize;
            while cell < NN_CELLS {
                let index = (oc * NN_CELLS + cell) * NN_CPU_BATCH;
                lane_residual_relu(
                    backend,
                    &mut output[index..index + NN_CPU_BATCH],
                    &skip[index..index + NN_CPU_BATCH],
                    active,
                );
                cell += 1;
            }
            oc += out_channel_step;
        }
    } else if apply_relu {
        let mut oc = 0usize;
        while oc < out_channels {
            let mut cell = 0usize;
            while cell < NN_CELLS {
                let index = (oc * NN_CELLS + cell) * NN_CPU_BATCH;
                lane_relu(backend, &mut output[index..index + NN_CPU_BATCH], active);
                cell += 1;
            }
            oc += out_channel_step;
        }
    }
}


// SIMD convolution kernels select the ISA once per complete convolution.  In
// v0.13 the hot inner multiply-add called lane_add_scaled(), which performed a
// runtime backend match millions of times per batch.  Keeping the same tensor
// layout and accumulation order but moving dispatch here removes that branch
// from the convolution inner loops.
macro_rules! conv3x3_simd_body {
    ($fill:path, $add:path, $relu:path, $residual_relu:path,
     $input:ident, $in_channels:ident, $output:ident, $out_channels:ident,
     $weights:ident, $bias:ident, $apply_relu:ident, $residual:ident, $active:ident, $oc_step:ident) => {{
        let mut oc = 0usize;
        while oc < $out_channels {
            let mut cell = 0usize;
            while cell < NN_CELLS {
                let out_index = (oc * NN_CELLS + cell) * NN_CPU_BATCH;
                unsafe { $fill($output.as_mut_ptr().add(out_index), $bias[oc], $active); }
                cell += 1;
            }
            oc += $oc_step;
        }

        oc = 0;
        while oc < $out_channels {
            let mut ic = 0usize;
            while ic < $in_channels {
                let mut ky = 0usize;
                while ky < 3 {
                    let mut kx = 0usize;
                    while kx < 3 {
                        let w = $weights[(((oc * $in_channels + ic) * 3 + ky) * 3) + kx];
                        let mut y = CONV3_START[ky];
                        while y < CONV3_END[ky] {
                            let iy = y + ky - 1;
                            let mut x = CONV3_START[kx];
                            while x < CONV3_END[kx] {
                                let ix = x + kx - 1;
                                let src_index = (ic * NN_CELLS + iy * 8 + ix) * NN_CPU_BATCH;
                                let dst_index = (oc * NN_CELLS + y * 8 + x) * NN_CPU_BATCH;
                                unsafe {
                                    $add(
                                        $output.as_mut_ptr().add(dst_index),
                                        $input.as_ptr().add(src_index),
                                        w,
                                        $active,
                                    );
                                }
                                x += 1;
                            }
                            y += 1;
                        }
                        kx += 1;
                    }
                    ky += 1;
                }
                ic += 1;
            }
            oc += $oc_step;
        }

        if let Some(skip) = $residual {
            debug_assert!(skip.len() >= $out_channels * NN_CELLS * NN_CPU_BATCH);
            let mut oc = 0usize;
            while oc < $out_channels {
                let mut cell = 0usize;
                while cell < NN_CELLS {
                    let index = (oc * NN_CELLS + cell) * NN_CPU_BATCH;
                    unsafe {
                        $residual_relu(
                            $output.as_mut_ptr().add(index),
                            skip.as_ptr().add(index),
                            $active,
                        );
                    }
                    cell += 1;
                }
                oc += $oc_step;
            }
        } else if $apply_relu {
            let mut oc = 0usize;
            while oc < $out_channels {
                let mut cell = 0usize;
                while cell < NN_CELLS {
                    let index = (oc * NN_CELLS + cell) * NN_CPU_BATCH;
                    unsafe { $relu($output.as_mut_ptr().add(index), $active); }
                    cell += 1;
                }
                oc += $oc_step;
            }
        }
    }};
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn conv3x3_batch_neon(
    input: &[f32],
    in_channels: usize,
    output: &mut [f32],
    out_channels: usize,
    weights: &[f32],
    bias: &[f32],
    apply_relu: bool,
    residual: Option<&[f32]>,
    active: usize,
    out_channel_step: usize,
) {
    conv3x3_simd_body!(
        lane_fill_neon, lane_add_scaled_neon, lane_relu_neon, lane_residual_relu_neon,
        input, in_channels, output, out_channels, weights, bias, apply_relu, residual, active, out_channel_step
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn conv3x3_batch_avx2(
    input: &[f32],
    in_channels: usize,
    output: &mut [f32],
    out_channels: usize,
    weights: &[f32],
    bias: &[f32],
    apply_relu: bool,
    residual: Option<&[f32]>,
    active: usize,
    out_channel_step: usize,
) {
    conv3x3_simd_body!(
        lane_fill_avx2, lane_add_scaled_avx2, lane_relu_avx2, lane_residual_relu_avx2,
        input, in_channels, output, out_channels, weights, bias, apply_relu, residual, active, out_channel_step
    );
}

#[inline]
#[allow(unsafe_code)]
fn conv3x3_batch(
    backend: CpuBackendKind,
    input: &[f32],
    in_channels: usize,
    output: &mut [f32],
    out_channels: usize,
    weights: &[f32],
    bias: &[f32],
    apply_relu: bool,
    residual: Option<&[f32]>,
    active: usize,
    out_channel_step: usize,
) {
    match backend {
        CpuBackendKind::Scalar => conv3x3_batch_generic(
            CpuBackendKind::Scalar, input, in_channels, output, out_channels,
            weights, bias, apply_relu, residual, active, out_channel_step,
        ),
        CpuBackendKind::Neon => {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                conv3x3_batch_neon(
                    input, in_channels, output, out_channels, weights, bias,
                    apply_relu, residual, active, out_channel_step,
                );
            }
            #[cfg(not(target_arch = "aarch64"))]
            conv3x3_batch_generic(
                CpuBackendKind::Scalar, input, in_channels, output, out_channels,
                weights, bias, apply_relu, residual, active, out_channel_step,
            );
        }
        CpuBackendKind::Avx2 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe {
                conv3x3_batch_avx2(
                    input, in_channels, output, out_channels, weights, bias,
                    apply_relu, residual, active, out_channel_step,
                );
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            conv3x3_batch_generic(
                CpuBackendKind::Scalar, input, in_channels, output, out_channels,
                weights, bias, apply_relu, residual, active, out_channel_step,
            );
        }
    }

    if out_channel_step == 2 {
        let channel_len = NN_CELLS * NN_CPU_BATCH;
        let mut oc = 0usize;
        while oc < out_channels {
            let src = oc * channel_len;
            let dst = (oc + 1) * channel_len;
            output.copy_within(src..src + channel_len, dst);
            oc += 2;
        }
    }
}

fn dense_batch_soa(
    backend: CpuBackendKind,
    input: &[f32],
    in_len: usize,
    output: &mut [f32],
    out_len: usize,
    weights: &[f32],
    bias: &[f32],
    apply_relu: bool,
    active: usize,
) {
    let mut o = 0usize;
    while o < out_len {
        let out_index = o * NN_CPU_BATCH;
        lane_fill(backend, &mut output[out_index..out_index + NN_CPU_BATCH], bias[o], active);
        let mut i = 0usize;
        while i < in_len {
            let in_index = i * NN_CPU_BATCH;
            lane_add_scaled(
                backend,
                &mut output[out_index..out_index + NN_CPU_BATCH],
                &input[in_index..in_index + NN_CPU_BATCH],
                weights[o * in_len + i],
                active,
            );
            i += 1;
        }
        if apply_relu {
            lane_relu(backend, &mut output[out_index..out_index + NN_CPU_BATCH], active);
        }
        o += 1;
    }
}

fn softmax3(logits: [f32; 3]) -> Wdl {
    let max = logits[0].max(logits[1]).max(logits[2]);
    let a = ((logits[0] - max) as f64).exp();
    let b = ((logits[1] - max) as f64).exp();
    let c = ((logits[2] - max) as f64).exp();
    let sum = a + b + c;
    Wdl {
        win: (a / sum) as f32,
        draw: (b / sum) as f32,
        loss: (c / sum) as f32,
    }
}

/// Stable count exposed for Python exporter/tests.
pub const fn model_weight_count() -> usize {
    NN_WEIGHT_COUNT
}

/// Encode a raw exact position into the same canonical 4-plane frame used by
/// `encode_state`; useful for cross-language conformance tests.
pub fn position_key_to_position(key: PositionKey) -> crate::Position {
    key.to_position()
}

// Compile channel-dependent loops and SIMD bounds as constants. Select once
// per evaluation batch, never per convolution or per move.
macro_rules! layout {
    ($name:ident, $blocks:expr, $channels:expr) => {
        mod $name {
            use super::*;
            const NN_RESIDUAL_BLOCKS: usize = $blocks;
            const NN_CHANNELS: usize = $channels;
            include!("nn_kernel.rs");
        }
    };
}
layout!(compact, 4, 64);
layout!(small, 6, 64);
layout!(medium, 10, 128);
layout!(large, 15, 128);
pub use small::{NN_WEIGHT_COUNT, NN_POLICY_FEATURES};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture { Compact, Small, Medium, Large }

impl Architecture {
    fn parse(header: &[u8]) -> Result<Self, ModelError> {
        match (take_u16(header, 8), take_u16(header, 18), take_u16(header, 16)) {
            (2, 4, 64) => Ok(Self::Compact),
            (1 | 2, 6, 64) => Ok(Self::Small),
            (2, 10, 128) => Ok(Self::Medium),
            (2, 15, 128) => Ok(Self::Large),
            _ => Err(ModelError::ArchitectureMismatch),
        }
    }
    pub const fn channels(self) -> usize {
        match self { Self::Compact | Self::Small => 64, _ => 128 }
    }
    pub const fn blocks(self) -> usize {
        match self { Self::Compact => 4, Self::Small => 6, Self::Medium => 10, Self::Large => 15 }
    }
    pub const fn weights(self) -> usize {
        match self {
            Self::Compact => compact::NN_WEIGHT_COUNT,
            Self::Small => small::NN_WEIGHT_COUNT,
            Self::Medium => medium::NN_WEIGHT_COUNT,
            Self::Large => large::NN_WEIGHT_COUNT,
        }
    }
}

/// Allocate only a whitelisted layout. Buffer the many four-byte reads.
pub fn read_model<R: Read>(reader: R) -> Result<(ModelHeader, Vec<f32>), ModelError> {
    let mut reader = std::io::BufReader::new(reader);
    let mut prefix = [0u8; NN_MODEL_HEADER_SIZE as usize];
    reader.read_exact(&mut prefix).map_err(|_| ModelError::Io)?;
    let mut weights = vec![0.0; Architecture::parse(&prefix)?.weights()];
    let header = load_model(&mut prefix.as_slice().chain(&mut reader), &mut weights)?;
    if reader.read(&mut [0u8]).map_err(|_| ModelError::Io)? != 0 {
        return Err(ModelError::ArchitectureMismatch);
    }
    Ok((header, weights))
}

pub enum CpuNetwork<'a> {
    Compact(compact::CpuNetwork<'a>),
    Small(small::CpuNetwork<'a>),
    Medium(medium::CpuNetwork<'a>),
    Large(large::CpuNetwork<'a>),
}

macro_rules! dispatch {
    ($net:expr, $method:ident $(, $arg:expr)*) => {
        match $net {
            Self::Compact(n) => n.$method($($arg),*),
            Self::Small(n) => n.$method($($arg),*),
            Self::Medium(n) => n.$method($($arg),*),
            Self::Large(n) => n.$method($($arg),*),
        }
    }
}

impl<'a> CpuNetwork<'a> {
    pub fn new(weights: &'a [f32], header: ModelHeader) -> Result<Self, ModelError> {
        Self::new_with_backend(weights, header, best_cpu_backend())
    }

    pub fn new_with_backend(weights: &'a [f32], h: ModelHeader, b: CpuBackendKind) -> Result<Self, ModelError> {
        match h.architecture {
            Architecture::Compact => compact::CpuNetwork::new_with_backend(weights, h, b).map(Self::Compact),
            Architecture::Small => small::CpuNetwork::new_with_backend(weights, h, b).map(Self::Small),
            Architecture::Medium => medium::CpuNetwork::new_with_backend(weights, h, b).map(Self::Medium),
            Architecture::Large => large::CpuNetwork::new_with_backend(weights, h, b).map(Self::Large),
        }
    }

    pub const fn backend_kind(&self) -> CpuBackendKind { dispatch!(self, backend_kind) }
    pub const fn backend_name(&self) -> &'static str { dispatch!(self, backend_name) }
    pub fn identity_residual_block_count(&self) -> usize { dispatch!(self, identity_residual_block_count) }
    pub const fn paired_output_compression_available(&self) -> bool { dispatch!(self, paired_output_compression_available) }
    pub const fn paired_output_compression_enabled(&self) -> bool { dispatch!(self, paired_output_compression_enabled) }
    pub fn set_paired_output_compression(&mut self, enable: bool) -> bool {
        dispatch!(self, set_paired_output_compression, enable)
    }
}

impl BatchEvaluator for CpuNetwork<'_> {
    fn cache_epoch(&self) -> CacheEpoch { dispatch!(self, cache_epoch) }
    fn evaluate_batch(&mut self, requests: &[BatchEvaluationRequest], moves: &[Move],
                      priors: &mut [f32], wdls: &mut [Wdl]) -> Result<(), EvaluationError> {
        dispatch!(self, evaluate_batch, requests, moves, priors, wdls)
    }
}
