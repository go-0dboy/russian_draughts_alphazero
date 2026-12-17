//! Shared CPU inference service for multi-game self-play.
//!
//! Each MCTS game owns its own search state, but games may submit neural
//! evaluation batches to shared CPU services. The service coalesces requests
//! up to the fixed NN batch width without sharing MCTS arenas or visits.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::mcts::{BatchEvaluationRequest, BatchEvaluator, CacheEpoch, EvaluationError, Wdl};
use crate::nn::{CpuBackendKind, CpuNetwork, ModelError, ModelHeader, NN_CPU_BATCH, NN_WEIGHT_COUNT};
use crate::{Move, DEFAULT_MOVE_BUFFER_CAPACITY};

pub const SHARED_MAX_CLIENTS: usize = 8;
pub const SHARED_MAX_MOVES: usize = NN_CPU_BATCH * DEFAULT_MOVE_BUFFER_CAPACITY;

#[derive(Debug, Clone, Copy)]
pub struct SharedInferenceConfig {
    /// Maximum delay after the first pending request while trying to fill the
    /// CPU batch. Notifications do not end the window early unless the batch
    /// is full; this avoids timing-dependent underfilled batches.
    pub coalesce_micros: u64,
}

impl Default for SharedInferenceConfig {
    fn default() -> Self {
        Self { coalesce_micros: 50 }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedInferenceStats {
    pub backend_batches: u64,
    pub evaluations: u64,
    pub client_calls: u64,
    pub client_wait_nanos: u64,
    pub compute_nanos: u64,
    /// Index 1..=NN_CPU_BATCH stores the number of backend batches of that size.
    pub batch_histogram: [u64; NN_CPU_BATCH + 1],
}

impl SharedInferenceStats {
    pub fn average_batch(self) -> f64 {
        if self.backend_batches == 0 {
            0.0
        } else {
            self.evaluations as f64 / self.backend_batches as f64
        }
    }

    pub fn average_client_wait_micros(self) -> f64 {
        if self.client_calls == 0 {
            0.0
        } else {
            self.client_wait_nanos as f64 / self.client_calls as f64 / 1_000.0
        }
    }

    pub fn average_compute_micros(self) -> f64 {
        if self.backend_batches == 0 {
            0.0
        } else {
            self.compute_nanos as f64 / self.backend_batches as f64 / 1_000.0
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Idle,
    Pending,
    Processing,
    Ready,
    Failed,
}

struct Slot {
    state: SlotState,
    request_count: usize,
    move_count: usize,
    processed_requests: usize,
    requests: [BatchEvaluationRequest; NN_CPU_BATCH],
    moves: [Move; SHARED_MAX_MOVES],
    priors: [f32; SHARED_MAX_MOVES],
    wdls: [Wdl; NN_CPU_BATCH],
    error: Option<EvaluationError>,
}

impl Slot {
    fn new() -> Self {
        Self {
            state: SlotState::Idle,
            request_count: 0,
            move_count: 0,
            processed_requests: 0,
            requests: [BatchEvaluationRequest::EMPTY; NN_CPU_BATCH],
            moves: [Move::EMPTY; SHARED_MAX_MOVES],
            priors: [0.0; SHARED_MAX_MOVES],
            wdls: [Wdl::DRAW; NN_CPU_BATCH],
            error: None,
        }
    }

    fn clear_for_submit(&mut self) {
        self.request_count = 0;
        self.move_count = 0;
        self.processed_requests = 0;
        self.error = None;
    }
}

struct State {
    shutdown: bool,
    slots: [Slot; SHARED_MAX_CLIENTS],
    stats: SharedInferenceStats,
    next_slot: usize,
}

impl State {
    fn new() -> Self {
        Self {
            shutdown: false,
            slots: std::array::from_fn(|_| Slot::new()),
            stats: SharedInferenceStats::default(),
            next_slot: 0,
        }
    }

    fn has_pending(&self) -> bool {
        self.slots.iter().any(|slot| {
            (slot.state == SlotState::Pending || slot.state == SlotState::Processing)
                && slot.processed_requests < slot.request_count
        })
    }

    fn pending_requests(&self) -> usize {
        self.slots
            .iter()
            .map(|slot| {
                if slot.state == SlotState::Pending || slot.state == SlotState::Processing {
                    slot.request_count.saturating_sub(slot.processed_requests)
                } else {
                    0
                }
            })
            .sum()
    }
}

struct SharedInner {
    state: Mutex<State>,
    cv: Condvar,
    epoch: CacheEpoch,
    backend: CpuBackendKind,
}

#[inline]
fn lock_state(inner: &SharedInner) -> MutexGuard<'_, State> {
    inner.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn fail_service(inner: &SharedInner) {
    let mut state = lock_state(inner);
    state.shutdown = true;
    for slot in &mut state.slots {
        if slot.state == SlotState::Pending || slot.state == SlotState::Processing {
            slot.error = Some(EvaluationError::Unavailable);
            slot.state = SlotState::Failed;
        }
    }
    inner.cv.notify_all();
}

pub struct SharedInferenceHub {
    inner: Arc<SharedInner>,
    service: Option<JoinHandle<()>>,
}

impl SharedInferenceHub {
    pub fn spawn(
        weights: Vec<f32>,
        header: ModelHeader,
        backend: CpuBackendKind,
        config: SharedInferenceConfig,
    ) -> Result<Self, ModelError> {
        if weights.len() < NN_WEIGHT_COUNT {
            return Err(ModelError::CapacityExceeded);
        }
        if !backend.is_available() {
            return Err(ModelError::ArchitectureMismatch);
        }
        let epoch = CacheEpoch::new(header.model_family, header.model_version);
        let inner = Arc::new(SharedInner {
            state: Mutex::new(State::new()),
            cv: Condvar::new(),
            epoch,
            backend,
        });
        let service_inner = Arc::clone(&inner);
        let failure_inner = Arc::clone(&inner);
        let service = thread::Builder::new()
            .name("rdz-nn-service".to_string())
            .spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    service_loop(service_inner, weights, header, backend, config)
                }));
                match result {
                    Ok(Ok(())) => {}
                    Ok(Err(())) | Err(_) => fail_service(&failure_inner),
                }
            })
            .map_err(|_| ModelError::Io)?;
        Ok(Self {
            inner,
            service: Some(service),
        })
    }

    pub fn client(&self, slot: usize) -> Option<SharedInferenceClient> {
        if slot >= SHARED_MAX_CLIENTS {
            return None;
        }
        Some(SharedInferenceClient {
            inner: Arc::clone(&self.inner),
            slot,
        })
    }

    pub fn backend_name(&self) -> &'static str {
        self.inner.backend.name()
    }

    pub fn stats(&self) -> SharedInferenceStats {
        lock_state(&self.inner).stats
    }
}

impl Drop for SharedInferenceHub {
    fn drop(&mut self) {
        fail_service(&self.inner);
        if let Some(handle) = self.service.take() {
            let _ = handle.join();
        }
    }
}

pub struct SharedInferenceClient {
    inner: Arc<SharedInner>,
    slot: usize,
}

impl BatchEvaluator for SharedInferenceClient {
    fn cache_epoch(&self) -> CacheEpoch {
        self.inner.epoch
    }

    fn evaluate_batch(
        &mut self,
        requests: &[BatchEvaluationRequest],
        legal_moves: &[Move],
        priors: &mut [f32],
        wdls: &mut [Wdl],
    ) -> Result<(), EvaluationError> {
        if requests.is_empty() {
            return Ok(());
        }
        if requests.len() > NN_CPU_BATCH
            || legal_moves.len() > SHARED_MAX_MOVES
            || priors.len() < legal_moves.len()
            || wdls.len() < requests.len()
        {
            return Err(EvaluationError::InvalidOutput);
        }

        let wait_started = Instant::now();
        let mut guard = lock_state(&self.inner);
        if guard.shutdown {
            return Err(EvaluationError::Unavailable);
        }
        while guard.slots[self.slot].state != SlotState::Idle {
            if guard.shutdown {
                return Err(EvaluationError::Unavailable);
            }
            guard = self
                .inner
                .cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if guard.shutdown {
            return Err(EvaluationError::Unavailable);
        }

        {
            let slot = &mut guard.slots[self.slot];
            slot.clear_for_submit();
            slot.request_count = requests.len();
            slot.move_count = legal_moves.len();
            slot.requests[..requests.len()].copy_from_slice(requests);
            slot.moves[..legal_moves.len()].copy_from_slice(legal_moves);
            slot.state = SlotState::Pending;
        }
        guard.stats.client_calls += 1;
        self.inner.cv.notify_all();

        loop {
            match guard.slots[self.slot].state {
                SlotState::Ready => {
                    let slot = &mut guard.slots[self.slot];
                    priors[..legal_moves.len()].copy_from_slice(&slot.priors[..legal_moves.len()]);
                    wdls[..requests.len()].copy_from_slice(&slot.wdls[..requests.len()]);
                    slot.state = SlotState::Idle;
                    guard.stats.client_wait_nanos = guard
                        .stats
                        .client_wait_nanos
                        .saturating_add(wait_started.elapsed().as_nanos().min(u64::MAX as u128) as u64);
                    self.inner.cv.notify_all();
                    return Ok(());
                }
                SlotState::Failed => {
                    let slot = &mut guard.slots[self.slot];
                    let err = slot.error.unwrap_or(EvaluationError::Unavailable);
                    slot.state = SlotState::Idle;
                    guard.stats.client_wait_nanos = guard
                        .stats
                        .client_wait_nanos
                        .saturating_add(wait_started.elapsed().as_nanos().min(u64::MAX as u128) as u64);
                    self.inner.cv.notify_all();
                    return Err(err);
                }
                _ if guard.shutdown => {
                    let slot = &mut guard.slots[self.slot];
                    slot.error = Some(EvaluationError::Unavailable);
                    slot.state = SlotState::Idle;
                    guard.stats.client_wait_nanos = guard
                        .stats
                        .client_wait_nanos
                        .saturating_add(wait_started.elapsed().as_nanos().min(u64::MAX as u128) as u64);
                    self.inner.cv.notify_all();
                    return Err(EvaluationError::Unavailable);
                }
                _ => {
                    guard = self
                        .inner
                        .cv
                        .wait(guard)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
            }
        }
    }
}

fn service_loop(
    inner: Arc<SharedInner>,
    weights: Vec<f32>,
    header: ModelHeader,
    backend: CpuBackendKind,
    config: SharedInferenceConfig,
) -> Result<(), ()> {
    let mut network = CpuNetwork::new_with_backend(&weights, header, backend).map_err(|_| ())?;
    let mut merged_requests = [BatchEvaluationRequest::EMPTY; NN_CPU_BATCH];
    let mut merged_moves = [Move::EMPTY; SHARED_MAX_MOVES];
    let mut merged_priors = [0.0f32; SHARED_MAX_MOVES];
    let mut merged_wdls = [Wdl::DRAW; NN_CPU_BATCH];
    let mut map_slot = [0usize; NN_CPU_BATCH];
    let mut map_request = [0usize; NN_CPU_BATCH];
    let mut map_move_start = [0usize; NN_CPU_BATCH];
    let mut map_move_count = [0usize; NN_CPU_BATCH];

    loop {
        let mut guard = lock_state(&inner);
        while !guard.shutdown && !guard.has_pending() {
            guard = inner
                .cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if guard.shutdown {
            return Ok(());
        }

        if config.coalesce_micros != 0 && guard.pending_requests() < NN_CPU_BATCH {
            let deadline = Instant::now() + Duration::from_micros(config.coalesce_micros);
            while !guard.shutdown && guard.pending_requests() < NN_CPU_BATCH {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let timeout = deadline.saturating_duration_since(now);
                let (g, timed) = inner
                    .cv
                    .wait_timeout(guard, timeout)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                guard = g;
                if timed.timed_out() {
                    break;
                }
            }
            if guard.shutdown {
                return Ok(());
            }
        }

        let mut req_len = 0usize;
        let mut move_len = 0usize;
        let start_slot = guard.next_slot;
        let mut next_slot = start_slot;

        // Fair round-robin: take at most one request from each client per pass.
        // Repeat passes only if there is still room in the backend batch.
        loop {
            let mut progressed = false;
            let mut offset = 0usize;
            while offset < SHARED_MAX_CLIENTS && req_len < NN_CPU_BATCH {
                let slot_index = (start_slot + offset) % SHARED_MAX_CLIENTS;
                let slot = &mut guard.slots[slot_index];
                if (slot.state == SlotState::Pending || slot.state == SlotState::Processing)
                    && slot.processed_requests < slot.request_count
                {
                    slot.state = SlotState::Processing;
                    let local_index = slot.processed_requests;
                    let req = slot.requests[local_index];
                    let local_start = req.move_offset as usize;
                    let local_count = req.move_count as usize;
                    if local_start + local_count > slot.move_count
                        || move_len + local_count > SHARED_MAX_MOVES
                    {
                        slot.error = Some(EvaluationError::InvalidOutput);
                        slot.state = SlotState::Failed;
                    } else {
                        merged_moves[move_len..move_len + local_count]
                            .copy_from_slice(&slot.moves[local_start..local_start + local_count]);
                        merged_requests[req_len] = BatchEvaluationRequest {
                            state: req.state,
                            move_offset: move_len as u32,
                            move_count: req.move_count,
                            _reserved: 0,
                        };
                        map_slot[req_len] = slot_index;
                        map_request[req_len] = local_index;
                        map_move_start[req_len] = local_start;
                        map_move_count[req_len] = local_count;
                        move_len += local_count;
                        req_len += 1;
                        slot.processed_requests += 1;
                        next_slot = (slot_index + 1) % SHARED_MAX_CLIENTS;
                        progressed = true;
                    }
                }
                offset += 1;
            }
            if req_len == NN_CPU_BATCH || !progressed {
                break;
            }
        }
        guard.next_slot = next_slot;

        if req_len == 0 {
            inner.cv.notify_all();
            drop(guard);
            continue;
        }
        drop(guard);

        let compute_started = Instant::now();
        let result = network.evaluate_batch(
            &merged_requests[..req_len],
            &merged_moves[..move_len],
            &mut merged_priors[..move_len],
            &mut merged_wdls[..req_len],
        );
        let compute_nanos = compute_started.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        let mut guard = lock_state(&inner);
        if guard.shutdown {
            return Ok(());
        }
        guard.stats.backend_batches += 1;
        guard.stats.evaluations += req_len as u64;
        guard.stats.compute_nanos = guard.stats.compute_nanos.saturating_add(compute_nanos);
        guard.stats.batch_histogram[req_len] += 1;
        match result {
            Ok(()) => {
                for i in 0..req_len {
                    let slot_index = map_slot[i];
                    let request_index = map_request[i];
                    let local_start = map_move_start[i];
                    let count = map_move_count[i];
                    let merged_start = merged_requests[i].move_offset as usize;
                    let slot = &mut guard.slots[slot_index];
                    if slot.state == SlotState::Failed {
                        continue;
                    }
                    slot.priors[local_start..local_start + count]
                        .copy_from_slice(&merged_priors[merged_start..merged_start + count]);
                    slot.wdls[request_index] = merged_wdls[i];
                }
                for slot in &mut guard.slots {
                    if slot.state == SlotState::Processing {
                        if slot.processed_requests == slot.request_count {
                            slot.state = SlotState::Ready;
                        } else {
                            slot.state = SlotState::Pending;
                        }
                    }
                }
            }
            Err(err) => {
                for i in 0..req_len {
                    let slot = &mut guard.slots[map_slot[i]];
                    slot.error = Some(err);
                    slot.state = SlotState::Failed;
                }
            }
        }
        inner.cv.notify_all();
    }
}
