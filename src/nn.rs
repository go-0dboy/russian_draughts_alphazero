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
pub const NN_MODEL_FORMAT_VERSION: u16 = 1;
pub const NN_MODEL_HEADER_SIZE: u16 = 64;
pub const NN_ARCHITECTURE_ID: u16 = 2;

pub const NN_BOARD: usize = 8;
pub const NN_CELLS: usize = NN_BOARD * NN_BOARD;
pub const NN_INPUT_PLANES: usize = 41;
pub const NN_CHANNELS: usize = 64;
pub const NN_RESIDUAL_BLOCKS: usize = 6;
pub const NN_VALUE_HIDDEN: usize = 64;
pub const NN_POLICY_HIDDEN: usize = 64;
pub const NN_POLICY_FEATURES: usize = 4 * NN_CHANNELS + 104;

const POLICY_GLOBAL_FEATURE: usize = 0;
const POLICY_FROM_FEATURE: usize = POLICY_GLOBAL_FEATURE + NN_CHANNELS;
const POLICY_TO_FEATURE: usize = POLICY_FROM_FEATURE + NN_CHANNELS;
const POLICY_CAPTURED_FEATURE: usize = POLICY_TO_FEATURE + NN_CHANNELS;
const POLICY_FROM_ONEHOT_FEATURE: usize = POLICY_CAPTURED_FEATURE + NN_CHANNELS;
const POLICY_TO_ONEHOT_FEATURE: usize = POLICY_FROM_ONEHOT_FEATURE + 32;
const POLICY_CAPTURE_MASK_FEATURE: usize = POLICY_TO_ONEHOT_FEATURE + 32;
const POLICY_META_FEATURE: usize = POLICY_CAPTURE_MASK_FEATURE + 32;

const STEM_W_LEN: usize = NN_CHANNELS * NN_INPUT_PLANES * 3 * 3;
const STEM_B_LEN: usize = NN_CHANNELS;
const RES_CONV_W_LEN: usize = NN_CHANNELS * NN_CHANNELS * 3 * 3;
const RES_CONV_B_LEN: usize = NN_CHANNELS;
const RES_BLOCK_LEN: usize = 2 * (RES_CONV_W_LEN + RES_CONV_B_LEN);
const VALUE_W1_LEN: usize = NN_VALUE_HIDDEN * NN_CHANNELS;
const VALUE_B1_LEN: usize = NN_VALUE_HIDDEN;
const VALUE_W2_LEN: usize = 3 * NN_VALUE_HIDDEN;
const VALUE_B2_LEN: usize = 3;
const POLICY_W1_LEN: usize = NN_POLICY_HIDDEN * NN_POLICY_FEATURES;
const POLICY_B1_LEN: usize = NN_POLICY_HIDDEN;
const POLICY_W2_LEN: usize = NN_POLICY_HIDDEN;
const POLICY_B2_LEN: usize = 1;

const STEM_W: usize = 0;
const STEM_B: usize = STEM_W + STEM_W_LEN;
const RES_BASE: usize = STEM_B + STEM_B_LEN;
const VALUE_W1: usize = RES_BASE + NN_RESIDUAL_BLOCKS * RES_BLOCK_LEN;
const VALUE_B1: usize = VALUE_W1 + VALUE_W1_LEN;
const VALUE_W2: usize = VALUE_B1 + VALUE_B1_LEN;
const VALUE_B2: usize = VALUE_W2 + VALUE_W2_LEN;
const POLICY_W1: usize = VALUE_B2 + VALUE_B2_LEN;
const POLICY_B1: usize = POLICY_W1 + POLICY_W1_LEN;
const POLICY_W2: usize = POLICY_B1 + POLICY_B1_LEN;
const POLICY_B2: usize = POLICY_W2 + POLICY_W2_LEN;
pub const NN_WEIGHT_COUNT: usize = POLICY_B2 + POLICY_B2_LEN;

const PLAYABLE_MASK_PLANE: usize = 32;
const SCALAR_BASE: usize = 33;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelHeader {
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

/// Load the fixed v1 model into caller-owned contiguous f32 storage.
pub fn load_model<R: Read>(
    reader: &mut R,
    weights: &mut [f32],
) -> Result<ModelHeader, ModelError> {
    if weights.len() < NN_WEIGHT_COUNT {
        return Err(ModelError::CapacityExceeded);
    }
    let mut header = [0u8; NN_MODEL_HEADER_SIZE as usize];
    reader.read_exact(&mut header).map_err(|_| ModelError::Io)?;
    if &header[0..8] != NN_MODEL_MAGIC.as_slice() {
        return Err(ModelError::InvalidMagic);
    }
    if take_u16(&header, 8) != NN_MODEL_FORMAT_VERSION {
        return Err(ModelError::UnsupportedVersion);
    }
    if take_u16(&header, 10) != NN_MODEL_HEADER_SIZE
        || take_u16(&header, 12) != NN_ARCHITECTURE_ID
        || take_u16(&header, 14) as usize != NN_INPUT_PLANES
        || take_u16(&header, 16) as usize != NN_CHANNELS
        || take_u16(&header, 18) as usize != NN_RESIDUAL_BLOCKS
        || take_u16(&header, 20) as usize != NN_VALUE_HIDDEN
        || take_u16(&header, 22) as usize != NN_POLICY_HIDDEN
        || take_u16(&header, 24) as usize != NN_POLICY_FEATURES
        || take_u32(&header, 28) as usize != NN_WEIGHT_COUNT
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
    while i < NN_WEIGHT_COUNT {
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
const TRUNK_FEATURES: usize = NN_CHANNELS * NN_CELLS;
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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn dot_channels_neon(a: *const f32, b: *const f32) -> f32 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i < NN_CHANNELS {
        acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(a.add(i)), vld1q_f32(b.add(i))));
        i += 4;
    }
    let mut tmp = [0.0f32; 4];
    vst1q_f32(tmp.as_mut_ptr(), acc);
    tmp[0] + tmp[1] + tmp[2] + tmp[3]
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn dot_channels_avx2(a: *const f32, b: *const f32) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i < NN_CHANNELS {
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i))));
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    tmp.iter().copied().sum()
}

#[inline(always)]
fn dot_channels_scalar(a: &[f32; NN_CHANNELS], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let mut i = 0usize;
    while i < NN_CHANNELS {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[inline(always)]
#[allow(unsafe_code)]
fn dot_channels(backend: CpuBackendKind, a: &[f32; NN_CHANNELS], b: &[f32]) -> f32 {
    debug_assert!(b.len() >= NN_CHANNELS);
    match backend {
        CpuBackendKind::Scalar => dot_channels_scalar(a, b),
        CpuBackendKind::Neon => {
            #[cfg(target_arch = "aarch64")]
            unsafe { dot_channels_neon(a.as_ptr(), b.as_ptr()) }
            #[cfg(not(target_arch = "aarch64"))]
            dot_channels_scalar(a, b)
        }
        CpuBackendKind::Avx2 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe { dot_channels_avx2(a.as_ptr(), b.as_ptr()) }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            dot_channels_scalar(a, b)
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

/// Portable, caller-weight-backed inference engine. The default constructor
/// selects the best available CPU backend at runtime. No heap allocation occurs
/// during inference and no model conversion is needed between ARM and x86.
pub struct CpuNetwork<'a> {
    weights: &'a [f32],
    epoch: CacheEpoch,
    backend: CpuBackendKind,
    identity_residual_blocks: [bool; NN_RESIDUAL_BLOCKS],
    paired_output_compression_available: bool,
    paired_output_compression_enabled: bool,
    input: Box<[f32; INPUT_FEATURES * NN_CPU_BATCH]>,
    feat_a: Box<[f32; TRUNK_FEATURES * NN_CPU_BATCH]>,
    feat_b: Box<[f32; TRUNK_FEATURES * NN_CPU_BATCH]>,
    feat_c: Box<[f32; TRUNK_FEATURES * NN_CPU_BATCH]>,
    global: [f32; NN_CHANNELS * NN_CPU_BATCH],
    value_hidden: [f32; NN_VALUE_HIDDEN * NN_CPU_BATCH],
    value_logits: [f32; 3 * NN_CPU_BATCH],
    policy_global_base: [f32; NN_POLICY_HIDDEN * NN_CPU_BATCH],
    policy_hidden: [f32; NN_POLICY_HIDDEN],
}

#[inline]
fn detect_identity_residual_blocks(weights: &[f32]) -> [bool; NN_RESIDUAL_BLOCKS] {
    let mut identity = [false; NN_RESIDUAL_BLOCKS];
    let mut block = 0usize;
    while block < NN_RESIDUAL_BLOCKS {
        let base = RES_BASE + block * RES_BLOCK_LEN;
        let c2w = base + RES_CONV_W_LEN + RES_CONV_B_LEN;
        let c2b = c2w + RES_CONV_W_LEN;
        identity[block] = weights[c2w..c2w + RES_CONV_W_LEN]
            .iter()
            .all(|&v| v == 0.0)
            && weights[c2b..c2b + RES_CONV_B_LEN]
                .iter()
                .all(|&v| v == 0.0);
        block += 1;
    }
    identity
}

#[inline]
fn conv_output_channels_are_exact_pairs(
    weights: &[f32],
    weight_start: usize,
    bias_start: usize,
    in_channels: usize,
) -> bool {
    let per_output = in_channels * 3 * 3;
    let mut oc = 0usize;
    while oc < NN_CHANNELS {
        if weights[bias_start + oc] != weights[bias_start + oc + 1] {
            return false;
        }
        let a = weight_start + oc * per_output;
        let b = weight_start + (oc + 1) * per_output;
        if weights[a..a + per_output] != weights[b..b + per_output] {
            return false;
        }
        oc += 2;
    }
    true
}

/// Detect the exact channel-pair symmetry produced by expand_model.py.  When
/// every active convolution emits identical channel pairs, only the even
/// output channel must be evaluated; copying it to the odd partner is exact.
/// Identity blocks need no symmetry check because they preserve paired input.
fn detect_paired_output_trunk(
    weights: &[f32],
    identity: &[bool; NN_RESIDUAL_BLOCKS],
) -> bool {
    if NN_CHANNELS % 2 != 0
        || !conv_output_channels_are_exact_pairs(weights, STEM_W, STEM_B, NN_INPUT_PLANES)
    {
        return false;
    }

    let mut block = 0usize;
    while block < NN_RESIDUAL_BLOCKS {
        if !identity[block] {
            let base = RES_BASE + block * RES_BLOCK_LEN;
            let c1w = base;
            let c1b = c1w + RES_CONV_W_LEN;
            let c2w = c1b + RES_CONV_B_LEN;
            let c2b = c2w + RES_CONV_W_LEN;
            if !conv_output_channels_are_exact_pairs(weights, c1w, c1b, NN_CHANNELS)
                || !conv_output_channels_are_exact_pairs(weights, c2w, c2b, NN_CHANNELS)
            {
                return false;
            }
        }
        block += 1;
    }
    true
}

impl<'a> CpuNetwork<'a> {
    pub fn new(weights: &'a [f32], header: ModelHeader) -> Result<Self, ModelError> {
        Self::new_with_backend(weights, header, best_cpu_backend())
    }

    pub fn new_with_backend(
        weights: &'a [f32],
        header: ModelHeader,
        backend: CpuBackendKind,
    ) -> Result<Self, ModelError> {
        if weights.len() < NN_WEIGHT_COUNT {
            return Err(ModelError::CapacityExceeded);
        }
        if !backend.is_available() {
            return Err(ModelError::ArchitectureMismatch);
        }
        let model_weights = &weights[..NN_WEIGHT_COUNT];
        let identity_residual_blocks = detect_identity_residual_blocks(model_weights);
        let paired_output_compression_available =
            detect_paired_output_trunk(model_weights, &identity_residual_blocks);
        Ok(Self {
            weights: model_weights,
            epoch: CacheEpoch::new(header.model_family, header.model_version),
            backend,
            identity_residual_blocks,
            paired_output_compression_available,
            paired_output_compression_enabled: paired_output_compression_available,
            input: vec![0.0; INPUT_FEATURES * NN_CPU_BATCH].into_boxed_slice().try_into().expect("fixed NN workspace size"),
            feat_a: vec![0.0; TRUNK_FEATURES * NN_CPU_BATCH].into_boxed_slice().try_into().expect("fixed NN workspace size"),
            feat_b: vec![0.0; TRUNK_FEATURES * NN_CPU_BATCH].into_boxed_slice().try_into().expect("fixed NN workspace size"),
            feat_c: vec![0.0; TRUNK_FEATURES * NN_CPU_BATCH].into_boxed_slice().try_into().expect("fixed NN workspace size"),
            global: [0.0; NN_CHANNELS * NN_CPU_BATCH],
            value_hidden: [0.0; NN_VALUE_HIDDEN * NN_CPU_BATCH],
            value_logits: [0.0; 3 * NN_CPU_BATCH],
            policy_global_base: [0.0; NN_POLICY_HIDDEN * NN_CPU_BATCH],
            policy_hidden: [0.0; NN_POLICY_HIDDEN],
        })
    }

    #[inline(always)]
    pub const fn backend_kind(&self) -> CpuBackendKind {
        self.backend
    }

    #[inline(always)]
    pub const fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    /// Number of residual blocks that are provably identity at inference time.
    /// A block is skipped only when every weight and bias in its second
    /// convolution is exactly zero.  Training never uses this Rust shortcut.
    #[inline]
    pub fn identity_residual_block_count(&self) -> usize {
        self.identity_residual_blocks.iter().filter(|&&v| v).count()
    }

    /// Whether the loaded model has exact paired output channels throughout
    /// every active trunk convolution. This is normally true immediately after
    /// 32x4 -> 64x6 function-preserving expansion and false after training.
    #[inline(always)]
    pub const fn paired_output_compression_available(&self) -> bool {
        self.paired_output_compression_available
    }

    #[inline(always)]
    pub const fn paired_output_compression_enabled(&self) -> bool {
        self.paired_output_compression_enabled
    }

    /// Diagnostic/reference switch. Enabling succeeds only when exact structural
    /// symmetry was detected at load time. Disabling always restores the full
    /// 64-output-channel convolution path.
    pub fn set_paired_output_compression(&mut self, enabled: bool) -> bool {
        self.paired_output_compression_enabled =
            enabled && self.paired_output_compression_available;
        self.paired_output_compression_enabled
    }

    fn trunk_batch(&mut self, requests: &[BatchEvaluationRequest]) {
        debug_assert!(requests.len() <= NN_CPU_BATCH);
        let out_channel_step = if self.paired_output_compression_enabled { 2 } else { 1 };
        let mut lane = 0usize;
        while lane < requests.len() {
            encode_state_lane(&requests[lane].state, lane, &mut self.input);
            lane += 1;
        }

        conv3x3_batch(
            self.backend,
            &self.input[..],
            NN_INPUT_PLANES,
            &mut self.feat_a[..],
            NN_CHANNELS,
            &self.weights[STEM_W..STEM_W + STEM_W_LEN],
            &self.weights[STEM_B..STEM_B + STEM_B_LEN],
            true,
            None,
            requests.len(),
            out_channel_step,
        );

        debug_assert!(NN_RESIDUAL_BLOCKS % 2 == 0);
        let mut block = 0usize;
        while block < NN_RESIDUAL_BLOCKS {
            // Process blocks in pairs so the pair input/output stays in feat_a.
            // This lets the common expanded-model case (both trailing blocks
            // identity) skip both convolutions with no feature-buffer copy.
            let even_identity = self.identity_residual_blocks[block];
            let odd_identity = self.identity_residual_blocks[block + 1];
            if even_identity && odd_identity {
                block += 2;
                continue;
            }

            // Even block: A -> B -> C + A.
            if even_identity {
                self.feat_c.copy_from_slice(&self.feat_a[..]);
            } else {
                let base0 = RES_BASE + block * RES_BLOCK_LEN;
                let c1w0 = base0;
                let c1b0 = c1w0 + RES_CONV_W_LEN;
                let c2w0 = c1b0 + RES_CONV_B_LEN;
                let c2b0 = c2w0 + RES_CONV_W_LEN;
                conv3x3_batch(
                    self.backend,
                    &self.feat_a[..],
                    NN_CHANNELS,
                    &mut self.feat_b[..],
                    NN_CHANNELS,
                    &self.weights[c1w0..c1w0 + RES_CONV_W_LEN],
                    &self.weights[c1b0..c1b0 + RES_CONV_B_LEN],
                    true,
                    None,
                    requests.len(),
                    out_channel_step,
                );
                conv3x3_batch(
                    self.backend,
                    &self.feat_b[..],
                    NN_CHANNELS,
                    &mut self.feat_c[..],
                    NN_CHANNELS,
                    &self.weights[c2w0..c2w0 + RES_CONV_W_LEN],
                    &self.weights[c2b0..c2b0 + RES_CONV_B_LEN],
                    false,
                    Some(&self.feat_a[..]),
                    requests.len(),
                    out_channel_step,
                );
            }
            block += 1;

            // Odd block: C -> B -> A + C.
            if odd_identity {
                self.feat_a.copy_from_slice(&self.feat_c[..]);
            } else {
                let base1 = RES_BASE + block * RES_BLOCK_LEN;
                let c1w1 = base1;
                let c1b1 = c1w1 + RES_CONV_W_LEN;
                let c2w1 = c1b1 + RES_CONV_B_LEN;
                let c2b1 = c2w1 + RES_CONV_W_LEN;
                conv3x3_batch(
                    self.backend,
                    &self.feat_c[..],
                    NN_CHANNELS,
                    &mut self.feat_b[..],
                    NN_CHANNELS,
                    &self.weights[c1w1..c1w1 + RES_CONV_W_LEN],
                    &self.weights[c1b1..c1b1 + RES_CONV_B_LEN],
                    true,
                    None,
                    requests.len(),
                    out_channel_step,
                );
                conv3x3_batch(
                    self.backend,
                    &self.feat_b[..],
                    NN_CHANNELS,
                    &mut self.feat_a[..],
                    NN_CHANNELS,
                    &self.weights[c2w1..c2w1 + RES_CONV_W_LEN],
                    &self.weights[c2b1..c2b1 + RES_CONV_B_LEN],
                    false,
                    Some(&self.feat_c[..]),
                    requests.len(),
                    out_channel_step,
                );
            }
            block += 1;
        }

        self.global.fill(0.0);
        let mut c = 0usize;
        while c < NN_CHANNELS {
            let mut sq = 0u8;
            while sq < 32 {
                let src = (c * NN_CELLS + cell_of_square(sq)) * NN_CPU_BATCH;
                let dst = c * NN_CPU_BATCH;
                lane_add_scaled(
                    self.backend,
                    &mut self.global[dst..dst + NN_CPU_BATCH],
                    &self.feat_a[src..src + NN_CPU_BATCH],
                    1.0,
                    requests.len(),
                );
                sq += 1;
            }
            let mut lane = 0usize;
            while lane < requests.len() {
                self.global[c * NN_CPU_BATCH + lane] *= 1.0 / 32.0;
                lane += 1;
            }
            c += 1;
        }

        // The global channel-wise policy contribution is identical for every
        // legal move in one state. Cache bias + global dot once per lane rather
        // than recomputing 64x32 multiply-adds for every candidate move.
        let mut lane = 0usize;
        while lane < requests.len() {
            let mut global_lane = [0.0f32; NN_CHANNELS];
            let mut c = 0usize;
            while c < NN_CHANNELS {
                global_lane[c] = self.global[c * NN_CPU_BATCH + lane];
                c += 1;
            }
            let mut h = 0usize;
            while h < NN_POLICY_HIDDEN {
                let w = &self.weights[POLICY_W1 + h * NN_POLICY_FEATURES..POLICY_W1 + (h + 1) * NN_POLICY_FEATURES];
                let mut sum = self.weights[POLICY_B1 + h];
                if self.backend == CpuBackendKind::Scalar {
                    let mut i = 0usize;
                    while i < NN_CHANNELS {
                        sum += global_lane[i] * w[i];
                        i += 1;
                    }
                } else {
                    sum += dot_channels(self.backend, &global_lane, &w[POLICY_GLOBAL_FEATURE..POLICY_FROM_FEATURE]);
                }
                self.policy_global_base[h * NN_CPU_BATCH + lane] = sum;
                h += 1;
            }
            lane += 1;
        }

        dense_batch_soa(
            self.backend,
            &self.global,
            NN_CHANNELS,
            &mut self.value_hidden,
            NN_VALUE_HIDDEN,
            &self.weights[VALUE_W1..VALUE_W1 + VALUE_W1_LEN],
            &self.weights[VALUE_B1..VALUE_B1 + VALUE_B1_LEN],
            true,
            requests.len(),
        );
        dense_batch_soa(
            self.backend,
            &self.value_hidden,
            NN_VALUE_HIDDEN,
            &mut self.value_logits,
            3,
            &self.weights[VALUE_W2..VALUE_W2 + VALUE_W2_LEN],
            &self.weights[VALUE_B2..VALUE_B2 + VALUE_B2_LEN],
            false,
            requests.len(),
        );
    }

    fn wdl_for_lane(&self, lane: usize) -> Wdl {
        softmax3([
            self.value_logits[lane],
            self.value_logits[NN_CPU_BATCH + lane],
            self.value_logits[2 * NN_CPU_BATCH + lane],
        ])
    }

    fn policy_logit(&mut self, state: &EvaluationState, mv: Move, lane: usize) -> f32 {
        let side = state.position().side_to_move;
        let from_sq = canonical_square(mv.from(), side);
        let to_sq = canonical_square(mv.to(), side);
        let from_cell = cell_of_square(from_sq);
        let to_cell = cell_of_square(to_sq);

        let mut from = [0.0f32; NN_CHANNELS];
        let mut to = [0.0f32; NN_CHANNELS];
        let mut captured = [0.0f32; NN_CHANNELS];
        let mut c = 0usize;
        while c < NN_CHANNELS {
            from[c] = self.feat_a[(c * NN_CELLS + from_cell) * NN_CPU_BATCH + lane];
            to[c] = self.feat_a[(c * NN_CELLS + to_cell) * NN_CPU_BATCH + lane];
            c += 1;
        }

        let mut captures = mv.captures();
        let capture_count = mv.capture_count() as usize;
        while captures != 0 {
            let sq = captures.trailing_zeros() as u8;
            captures &= captures - 1;
            let csq = canonical_square(sq, side);
            let cell = cell_of_square(csq);
            c = 0;
            while c < NN_CHANNELS {
                captured[c] += self.feat_a[(c * NN_CELLS + cell) * NN_CPU_BATCH + lane];
                c += 1;
            }
        }
        if capture_count != 0 {
            let inv = 1.0 / capture_count as f32;
            c = 0;
            while c < NN_CHANNELS {
                captured[c] *= inv;
                c += 1;
            }
        }

        let meta = [
            mv.capture_count() as f32 / 12.0,
            mv.captured_kings_count() as f32 / 12.0,
            mv.promotes() as u8 as f32,
            mv.moving_is_king() as u8 as f32,
            mv.ends_as_king() as u8 as f32,
            mv.is_capture() as u8 as f32,
            coordinates(from_sq).expect("packed move source square must be valid").1 as f32 / 7.0,
            coordinates(to_sq).expect("packed move destination square must be valid").1 as f32 / 7.0,
        ];

        let mut h = 0usize;
        while h < NN_POLICY_HIDDEN {
            let w = &self.weights[POLICY_W1 + h * NN_POLICY_FEATURES..POLICY_W1 + (h + 1) * NN_POLICY_FEATURES];
            let mut sum = self.policy_global_base[h * NN_CPU_BATCH + lane];
            if self.backend == CpuBackendKind::Scalar {
                // Global contribution was accumulated once in the exact old
                // scalar order. Continue with the move-dependent terms.
                let mut i = 0usize;
                while i < NN_CHANNELS { sum += from[i] * w[POLICY_FROM_FEATURE + i]; i += 1; }
                i = 0;
                while i < NN_CHANNELS { sum += to[i] * w[POLICY_TO_FEATURE + i]; i += 1; }
                i = 0;
                while i < NN_CHANNELS { sum += captured[i] * w[POLICY_CAPTURED_FEATURE + i]; i += 1; }
            } else {
                sum += dot_channels(self.backend, &from, &w[POLICY_FROM_FEATURE..POLICY_TO_FEATURE]);
                sum += dot_channels(self.backend, &to, &w[POLICY_TO_FEATURE..POLICY_CAPTURED_FEATURE]);
                sum += dot_channels(self.backend, &captured, &w[POLICY_CAPTURED_FEATURE..POLICY_FROM_ONEHOT_FEATURE]);
            }
            sum += w[POLICY_FROM_ONEHOT_FEATURE + from_sq as usize];
            sum += w[POLICY_TO_ONEHOT_FEATURE + to_sq as usize];

            let mut bits = mv.captures();
            while bits != 0 {
                let sq = bits.trailing_zeros() as u8;
                bits &= bits - 1;
                let csq = canonical_square(sq, side);
                sum += w[POLICY_CAPTURE_MASK_FEATURE + csq as usize];
            }
            let mut m = 0usize;
            while m < 8 {
                sum += meta[m] * w[POLICY_META_FEATURE + m];
                m += 1;
            }
            self.policy_hidden[h] = relu(sum);
            h += 1;
        }

        let mut sum = self.weights[POLICY_B2];
        h = 0;
        while h < NN_POLICY_HIDDEN {
            sum += self.policy_hidden[h] * self.weights[POLICY_W2 + h];
            h += 1;
        }
        sum
    }

    fn softmax_range(priors: &mut [f32]) -> Result<(), EvaluationError> {
        if priors.is_empty() {
            return Ok(());
        }
        let mut max = priors[0];
        let mut i = 1usize;
        while i < priors.len() {
            max = max.max(priors[i]);
            i += 1;
        }
        let mut sum = 0.0f64;
        i = 0;
        while i < priors.len() {
            let value = ((priors[i] - max) as f64).exp();
            priors[i] = value as f32;
            sum += value;
            i += 1;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(EvaluationError::InvalidOutput);
        }
        let inv = 1.0 / sum;
        i = 0;
        while i < priors.len() {
            priors[i] = (priors[i] as f64 * inv) as f32;
            i += 1;
        }
        Ok(())
    }

    fn evaluate_chunk(
        &mut self,
        requests: &[BatchEvaluationRequest],
        legal_moves: &[Move],
        priors: &mut [f32],
        wdls: &mut [Wdl],
        wdl_base: usize,
    ) -> Result<(), EvaluationError> {
        self.trunk_batch(requests);
        let mut lane = 0usize;
        while lane < requests.len() {
            let request = requests[lane];
            let start = request.move_offset as usize;
            let end = start
                .checked_add(request.move_count as usize)
                .ok_or(EvaluationError::InvalidOutput)?;
            if end > legal_moves.len() || end > priors.len() {
                return Err(EvaluationError::InvalidOutput);
            }
            wdls[wdl_base + lane] = self.wdl_for_lane(lane);
            let mut i = start;
            while i < end {
                priors[i] = self.policy_logit(&request.state, legal_moves[i], lane);
                i += 1;
            }
            Self::softmax_range(&mut priors[start..end])?;
            lane += 1;
        }
        Ok(())
    }
}

impl BatchEvaluator for CpuNetwork<'_> {
    fn cache_epoch(&self) -> CacheEpoch {
        self.epoch
    }

    fn evaluate_batch(
        &mut self,
        requests: &[BatchEvaluationRequest],
        legal_moves: &[Move],
        priors: &mut [f32],
        wdls: &mut [Wdl],
    ) -> Result<(), EvaluationError> {
        if wdls.len() < requests.len() || priors.len() < legal_moves.len() {
            return Err(EvaluationError::InvalidOutput);
        }
        let configured_backend = self.backend;
        let mut base = 0usize;
        while base < requests.len() {
            let end = (base + NN_CPU_BATCH).min(requests.len());
            let active = end - base;
            // AVX2 has a fixed 8-lane setup cost and was measured slower than
            // scalar for a single position on x86-64. Select once per chunk,
            // outside convolution inner loops. NEON remains profitable even at
            // batch=1 on the measured ARM64 target.
            self.backend = if configured_backend == CpuBackendKind::Avx2 && active == 1 {
                CpuBackendKind::Scalar
            } else {
                configured_backend
            };
            let result = self.evaluate_chunk(&requests[base..end], legal_moves, priors, wdls, base);
            self.backend = configured_backend;
            result?;
            base = end;
        }
        Ok(())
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
