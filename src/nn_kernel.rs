// Shared implementation instantiated once for each supported RDNN layout.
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

const TRUNK_FEATURES: usize = NN_CHANNELS * NN_CELLS;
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
            epoch: CacheEpoch::for_weights(header.model_family, header.model_version, header.weights_crc32),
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

        let mut block = 0usize;
        while block < NN_RESIDUAL_BLOCKS {
            // Process blocks in pairs so the pair input/output stays in feat_a.
            // This lets the common expanded-model case (both trailing blocks
            // identity) skip both convolutions with no feature-buffer copy.
            let even_identity = self.identity_residual_blocks[block];
            // An unpaired last block is followed by a virtual identity.
            let odd_identity = block + 1 == NN_RESIDUAL_BLOCKS
                || self.identity_residual_blocks[block + 1];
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

