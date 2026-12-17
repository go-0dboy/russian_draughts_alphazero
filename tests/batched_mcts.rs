use russian_draughts_engine::{
    BatchEvaluationRequest, BatchEvaluator, BatchSearchWorkspace, CacheEpoch, EvalBucket,
    EvaluationError, Game, MctsConfig, MctsEdge, MctsEngine, MctsNode, MctsScratch, Move,
    NoAdjudicator, PendingEvaluation, TtBucket, Wdl, DEFAULT_MOVE_BUFFER_CAPACITY,
    INVALID_EDGE, INVALID_NODE, MAX_SEARCH_DEPTH,
};

const NODES: usize = 2048;
const EDGES: usize = 16384;
const TT_BUCKETS: usize = 512;
const EVAL_BUCKETS: usize = 256;
const POLICY_VALUES: usize = 32768;
const BATCH: usize = 8;

#[derive(Default)]
struct CountingBatch {
    calls: u32,
    positions: u32,
    max_batch: usize,
}

impl BatchEvaluator for CountingBatch {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x4241_5443_4854_4553, 1)
    }

    fn evaluate_batch(
        &mut self,
        requests: &[BatchEvaluationRequest],
        legal_moves: &[Move],
        priors: &mut [f32],
        wdls: &mut [Wdl],
    ) -> Result<(), EvaluationError> {
        if requests.len() != wdls.len() || legal_moves.len() != priors.len() {
            return Err(EvaluationError::InvalidOutput);
        }
        self.calls += 1;
        self.positions += requests.len() as u32;
        self.max_batch = self.max_batch.max(requests.len());

        let mut r = 0usize;
        while r < requests.len() {
            let req = requests[r];
            let start = req.move_offset as usize;
            let count = req.move_count as usize;
            let end = start + count;
            if count == 0 || end > legal_moves.len() || end > priors.len() {
                return Err(EvaluationError::InvalidOutput);
            }
            let p = 1.0 / count as f32;
            let mut i = start;
            while i < end {
                priors[i] = p;
                i += 1;
            }
            wdls[r] = Wdl::DRAW;
            r += 1;
        }
        Ok(())
    }
}

#[test]
fn true_batched_search_submits_multiple_leaves_per_backend_call() {
    let mut nodes = [MctsNode::EMPTY; NODES];
    let mut edges = [MctsEdge::EMPTY; EDGES];
    let mut tt = [TtBucket::EMPTY; TT_BUCKETS];
    let mut eval = [EvalBucket::EMPTY; EVAL_BUCKETS];
    let mut policy = [0.0f32; POLICY_VALUES];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy,
        &mut scratch,
        MctsConfig {
            cpuct: 1.5,
            max_depth: 128,
            ..MctsConfig::default()
        },
    );

    let mut requests = [BatchEvaluationRequest::EMPTY; BATCH];
    let mut wdls = [Wdl::DRAW; BATCH];
    let mut pending = [PendingEvaluation::EMPTY; BATCH];
    let mut batch_moves = [Move::EMPTY; BATCH * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut batch_priors = [0.0f32; BATCH * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut path_nodes = [INVALID_NODE; BATCH * (MAX_SEARCH_DEPTH + 1)];
    let mut path_edges = [INVALID_EDGE; BATCH * MAX_SEARCH_DEPTH];
    let mut workspace = BatchSearchWorkspace::new(
        &mut requests,
        &mut wdls,
        &mut pending,
        &mut batch_moves,
        &mut batch_priors,
        &mut path_nodes,
        &mut path_edges,
    )
    .unwrap();

    let mut game = Game::initial();
    let before = game.search_key();
    let mut backend = CountingBatch::default();
    let mut adjudicator = NoAdjudicator;
    let result = engine
        .search_batched(&mut game, &mut backend, &mut adjudicator, 64, &mut workspace)
        .unwrap();

    assert_eq!(result.stats.simulations, 64);
    assert_eq!(engine.node(result.root).visits, 64);
    assert_eq!(game.search_key(), before);
    assert_eq!(result.stats.nn_batches, backend.calls);
    assert_eq!(result.stats.nn_evaluations, backend.positions);
    assert!(backend.max_batch > 1, "batching never aggregated more than one leaf");
    assert!(backend.calls < backend.positions, "backend was still called one leaf at a time");
    assert_eq!(result.stop_reason, None);
}

#[test]
fn batch_capacity_one_remains_a_valid_search_mode() {
    const ONE: usize = 1;
    let mut nodes = [MctsNode::EMPTY; 512];
    let mut edges = [MctsEdge::EMPTY; 4096];
    let mut tt = [TtBucket::EMPTY; 128];
    let mut eval = [EvalBucket::EMPTY; 128];
    let mut policy = [0.0f32; 8192];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy,
        &mut scratch,
        MctsConfig::default(),
    );
    let mut requests = [BatchEvaluationRequest::EMPTY; ONE];
    let mut wdls = [Wdl::DRAW; ONE];
    let mut pending = [PendingEvaluation::EMPTY; ONE];
    let mut batch_moves = [Move::EMPTY; ONE * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut batch_priors = [0.0f32; ONE * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut path_nodes = [INVALID_NODE; ONE * (MAX_SEARCH_DEPTH + 1)];
    let mut path_edges = [INVALID_EDGE; ONE * MAX_SEARCH_DEPTH];
    let mut workspace = BatchSearchWorkspace::new(
        &mut requests,
        &mut wdls,
        &mut pending,
        &mut batch_moves,
        &mut batch_priors,
        &mut path_nodes,
        &mut path_edges,
    )
    .unwrap();
    let mut backend = CountingBatch::default();
    let mut adjudicator = NoAdjudicator;
    let mut game = Game::initial();
    let result = engine
        .search_batched(&mut game, &mut backend, &mut adjudicator, 16, &mut workspace)
        .unwrap();
    assert_eq!(result.stats.simulations, 16);
    assert_eq!(backend.max_batch, 1);
}

struct ToggleBatch {
    fail: bool,
}

impl BatchEvaluator for ToggleBatch {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x544F_4747_4C45_4241, 1)
    }

    fn evaluate_batch(
        &mut self,
        requests: &[BatchEvaluationRequest],
        _legal_moves: &[Move],
        priors: &mut [f32],
        wdls: &mut [Wdl],
    ) -> Result<(), EvaluationError> {
        if self.fail {
            return Err(EvaluationError::Unavailable);
        }
        let mut r = 0usize;
        while r < requests.len() {
            let req = requests[r];
            let start = req.move_offset as usize;
            let count = req.move_count as usize;
            let p = 1.0 / count as f32;
            let mut i = start;
            while i < start + count {
                priors[i] = p;
                i += 1;
            }
            wdls[r] = Wdl::DRAW;
            r += 1;
        }
        Ok(())
    }
}

#[test]
fn failed_batch_is_cancelled_without_leaving_stale_evaluating_nodes() {
    const B: usize = 4;
    let mut nodes = [MctsNode::EMPTY; 512];
    let mut edges = [MctsEdge::EMPTY; 4096];
    let mut tt = [TtBucket::EMPTY; 128];
    let mut eval = [EvalBucket::EMPTY; 128];
    let mut policy = [0.0f32; 8192];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy,
        &mut scratch,
        MctsConfig::default(),
    );
    let mut requests = [BatchEvaluationRequest::EMPTY; B];
    let mut wdls = [Wdl::DRAW; B];
    let mut pending = [PendingEvaluation::EMPTY; B];
    let mut batch_moves = [Move::EMPTY; B * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut batch_priors = [0.0f32; B * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut path_nodes = [INVALID_NODE; B * (MAX_SEARCH_DEPTH + 1)];
    let mut path_edges = [INVALID_EDGE; B * MAX_SEARCH_DEPTH];
    let mut workspace = BatchSearchWorkspace::new(
        &mut requests,
        &mut wdls,
        &mut pending,
        &mut batch_moves,
        &mut batch_priors,
        &mut path_nodes,
        &mut path_edges,
    )
    .unwrap();
    let mut backend = ToggleBatch { fail: true };
    let mut adjudicator = NoAdjudicator;
    let mut game = Game::initial();
    let err = engine
        .search_batched(&mut game, &mut backend, &mut adjudicator, 8, &mut workspace)
        .unwrap_err();
    assert_eq!(err, russian_draughts_engine::SearchError::Evaluation(EvaluationError::Unavailable));

    backend.fail = false;
    let result = engine
        .search_batched(&mut game, &mut backend, &mut adjudicator, 8, &mut workspace)
        .unwrap();
    assert_eq!(result.stats.simulations, 8);
    assert_eq!(engine.node(result.root).visits, 8);
}

fn transposed_history_games_for_batch() -> (Game, Game) {
    use russian_draughts_engine::{generate_moves, square};
    fn sq(name: &str) -> u8 {
        let b = name.as_bytes();
        square(b[0] - b'a', b[1] - b'1').unwrap()
    }
    fn play(game: &mut Game, from: &str, to: &str) {
        let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
        let len = generate_moves(game.position(), &mut moves);
        let mv = moves[..len]
            .iter()
            .copied()
            .find(|m| m.from() == sq(from) && m.to() == sq(to))
            .expect("fixture move must be legal");
        game.play(mv);
    }
    let mut a = Game::initial();
    play(&mut a, "a3", "b4");
    play(&mut a, "h6", "g5");
    play(&mut a, "c3", "d4");
    let mut b = Game::initial();
    play(&mut b, "c3", "d4");
    play(&mut b, "h6", "g5");
    play(&mut b, "a3", "b4");
    (a, b)
}

struct PreviousPositionBatch {
    positive_parent: russian_draughts_engine::PositionKey,
    calls: u32,
}

impl BatchEvaluator for PreviousPositionBatch {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x4853_5452_595F_4241, 1)
    }

    fn evaluate_batch(
        &mut self,
        requests: &[BatchEvaluationRequest],
        legal_moves: &[Move],
        priors: &mut [f32],
        wdls: &mut [Wdl],
    ) -> Result<(), EvaluationError> {
        self.calls += 1;
        if requests.len() != wdls.len() || legal_moves.len() != priors.len() {
            return Err(EvaluationError::InvalidOutput);
        }
        for (r, req) in requests.iter().copied().enumerate() {
            let start = req.move_offset as usize;
            let end = start + req.move_count as usize;
            if req.move_count == 0 || end > legal_moves.len() || end > priors.len() {
                return Err(EvaluationError::InvalidOutput);
            }
            let p = 1.0 / req.move_count as f32;
            for prior in &mut priors[start..end] {
                *prior = p;
            }
            wdls[r] = if req.state.history_len > 1
                && req.state.history[1] == self.positive_parent
            {
                Wdl { win: 1.0, draw: 0.0, loss: 0.0 }
            } else {
                Wdl { win: 0.0, draw: 0.0, loss: 1.0 }
            };
        }
        Ok(())
    }
}

#[test]
fn batched_cache_identity_includes_ordered_network_history() {
    const B: usize = 2;
    let (mut a, mut b) = transposed_history_games_for_batch();
    let positive_parent = russian_draughts_engine::EvaluationState::from_game(&a).history[1];

    let mut nodes = [MctsNode::EMPTY; 512];
    let mut edges = [MctsEdge::EMPTY; 4096];
    let mut tt = [TtBucket::EMPTY; 128];
    let mut eval = [EvalBucket::EMPTY; 128];
    let mut policy = [0.0f32; 8192];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy,
        &mut scratch,
        MctsConfig::default(),
    );
    let mut requests = [BatchEvaluationRequest::EMPTY; B];
    let mut wdls = [Wdl::DRAW; B];
    let mut pending = [PendingEvaluation::EMPTY; B];
    let mut batch_moves = [Move::EMPTY; B * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut batch_priors = [0.0f32; B * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut path_nodes = [INVALID_NODE; B * (MAX_SEARCH_DEPTH + 1)];
    let mut path_edges = [INVALID_EDGE; B * MAX_SEARCH_DEPTH];
    let mut workspace = BatchSearchWorkspace::new(
        &mut requests,
        &mut wdls,
        &mut pending,
        &mut batch_moves,
        &mut batch_priors,
        &mut path_nodes,
        &mut path_edges,
    )
    .unwrap();
    let mut backend = PreviousPositionBatch {
        positive_parent,
        calls: 0,
    };
    let mut adjudicator = NoAdjudicator;

    let ra = engine
        .search_batched(&mut a, &mut backend, &mut adjudicator, 1, &mut workspace)
        .unwrap();
    assert_eq!(ra.root_value, 1.0);
    assert_eq!(backend.calls, 1);

    engine.reset_search_graph();
    let rb = engine
        .search_batched(&mut b, &mut backend, &mut adjudicator, 1, &mut workspace)
        .unwrap();
    assert_eq!(rb.root_value, -1.0);
    assert_eq!(backend.calls, 2);
    assert_eq!(rb.stats.eval_cache_hits, 0);
}

struct FailOnNthBatch {
    calls: u32,
    fail_on: u32,
}

impl BatchEvaluator for FailOnNthBatch {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x4641_494C_4E54_4842, 1)
    }

    fn evaluate_batch(
        &mut self,
        requests: &[BatchEvaluationRequest],
        legal_moves: &[Move],
        priors: &mut [f32],
        wdls: &mut [Wdl],
    ) -> Result<(), EvaluationError> {
        self.calls += 1;
        if self.calls == self.fail_on {
            return Err(EvaluationError::Unavailable);
        }
        if requests.len() != wdls.len() || legal_moves.len() != priors.len() {
            return Err(EvaluationError::InvalidOutput);
        }
        for (r, req) in requests.iter().copied().enumerate() {
            let start = req.move_offset as usize;
            let end = start + req.move_count as usize;
            if req.move_count == 0 || end > legal_moves.len() || end > priors.len() {
                return Err(EvaluationError::InvalidOutput);
            }
            let p = 1.0 / req.move_count as f32;
            for prior in &mut priors[start..end] {
                *prior = p;
            }
            wdls[r] = Wdl::DRAW;
        }
        Ok(())
    }
}

#[test]
fn backend_error_on_second_batch_cancels_only_pending_work_and_engine_recovers() {
    const B: usize = 4;
    let mut nodes = [MctsNode::EMPTY; 512];
    let mut edges = [MctsEdge::EMPTY; 4096];
    let mut tt = [TtBucket::EMPTY; 128];
    let mut eval = [EvalBucket::EMPTY; 128];
    let mut policy = [0.0f32; 8192];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes, &mut edges, &mut tt, &mut eval, &mut policy, &mut scratch,
        MctsConfig::default(),
    );
    let mut requests = [BatchEvaluationRequest::EMPTY; B];
    let mut wdls = [Wdl::DRAW; B];
    let mut pending = [PendingEvaluation::EMPTY; B];
    let mut batch_moves = [Move::EMPTY; B * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut batch_priors = [0.0f32; B * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut path_nodes = [INVALID_NODE; B * (MAX_SEARCH_DEPTH + 1)];
    let mut path_edges = [INVALID_EDGE; B * MAX_SEARCH_DEPTH];
    let mut workspace = BatchSearchWorkspace::new(
        &mut requests, &mut wdls, &mut pending, &mut batch_moves, &mut batch_priors,
        &mut path_nodes, &mut path_edges,
    )
    .unwrap();
    let mut backend = FailOnNthBatch { calls: 0, fail_on: 2 };
    let mut adjudicator = NoAdjudicator;
    let mut game = Game::initial();

    let err = engine
        .search_batched(&mut game, &mut backend, &mut adjudicator, 32, &mut workspace)
        .unwrap_err();
    assert_eq!(
        err,
        russian_draughts_engine::SearchError::Evaluation(EvaluationError::Unavailable)
    );
    assert_eq!(backend.calls, 2);
    for id in 0..engine.node_len() as u32 {
        assert_eq!(engine.node(id).flags & russian_draughts_engine::NODE_EVALUATING, 0);
    }

    backend.fail_on = u32::MAX;
    let result = engine
        .search_batched(&mut game, &mut backend, &mut adjudicator, 8, &mut workspace)
        .unwrap();
    assert_eq!(result.stop_reason, None);
    assert_eq!(result.stats.simulations, 8);
}

struct InvalidOneElementBatch {
    calls: u32,
    inject_on_call: u32,
    enabled: bool,
}

impl BatchEvaluator for InvalidOneElementBatch {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x494E_5641_4C49_4442, 1)
    }

    fn evaluate_batch(
        &mut self,
        requests: &[BatchEvaluationRequest],
        legal_moves: &[Move],
        priors: &mut [f32],
        wdls: &mut [Wdl],
    ) -> Result<(), EvaluationError> {
        self.calls += 1;
        if requests.len() != wdls.len() || legal_moves.len() != priors.len() {
            return Err(EvaluationError::InvalidOutput);
        }
        for (r, req) in requests.iter().copied().enumerate() {
            let start = req.move_offset as usize;
            let end = start + req.move_count as usize;
            if req.move_count == 0 || end > legal_moves.len() || end > priors.len() {
                return Err(EvaluationError::InvalidOutput);
            }
            let p = 1.0 / req.move_count as f32;
            for prior in &mut priors[start..end] {
                *prior = p;
            }
            wdls[r] = Wdl::DRAW;
        }
        if self.enabled && self.calls == self.inject_on_call && requests.len() > 1 {
            wdls[1].win = f32::NAN;
        }
        Ok(())
    }
}

#[test]
fn invalid_output_in_one_batch_element_cleans_remaining_pending_paths() {
    const B: usize = 4;
    let mut nodes = [MctsNode::EMPTY; 512];
    let mut edges = [MctsEdge::EMPTY; 4096];
    let mut tt = [TtBucket::EMPTY; 128];
    let mut eval = [EvalBucket::EMPTY; 128];
    let mut policy = [0.0f32; 8192];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes, &mut edges, &mut tt, &mut eval, &mut policy, &mut scratch,
        MctsConfig::default(),
    );
    let mut requests = [BatchEvaluationRequest::EMPTY; B];
    let mut wdls = [Wdl::DRAW; B];
    let mut pending = [PendingEvaluation::EMPTY; B];
    let mut batch_moves = [Move::EMPTY; B * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut batch_priors = [0.0f32; B * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut path_nodes = [INVALID_NODE; B * (MAX_SEARCH_DEPTH + 1)];
    let mut path_edges = [INVALID_EDGE; B * MAX_SEARCH_DEPTH];
    let mut workspace = BatchSearchWorkspace::new(
        &mut requests, &mut wdls, &mut pending, &mut batch_moves, &mut batch_priors,
        &mut path_nodes, &mut path_edges,
    )
    .unwrap();
    let mut backend = InvalidOneElementBatch {
        calls: 0,
        inject_on_call: 2,
        enabled: true,
    };
    let mut adjudicator = NoAdjudicator;
    let mut game = Game::initial();

    let err = engine
        .search_batched(&mut game, &mut backend, &mut adjudicator, 32, &mut workspace)
        .unwrap_err();
    assert_eq!(
        err,
        russian_draughts_engine::SearchError::Evaluation(EvaluationError::InvalidOutput)
    );
    for id in 0..engine.node_len() as u32 {
        assert_eq!(engine.node(id).flags & russian_draughts_engine::NODE_EVALUATING, 0);
    }

    backend.enabled = false;
    let result = engine
        .search_batched(&mut game, &mut backend, &mut adjudicator, 8, &mut workspace)
        .unwrap();
    assert_eq!(result.stop_reason, None);
}

#[test]
fn edge_exhaustion_during_batch_returns_partial_result_and_clears_pending_flags() {
    const B: usize = 4;
    let mut nodes = [MctsNode::EMPTY; 128];
    // Initial root needs seven edges. This capacity intentionally permits only
    // a small amount of the following batched expansion work.
    let mut edges = [MctsEdge::EMPTY; 15];
    let mut tt = [TtBucket::EMPTY; 64];
    let mut eval = [EvalBucket::EMPTY; 64];
    let mut policy = [0.0f32; 4096];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes, &mut edges, &mut tt, &mut eval, &mut policy, &mut scratch,
        MctsConfig::default(),
    );
    let mut requests = [BatchEvaluationRequest::EMPTY; B];
    let mut wdls = [Wdl::DRAW; B];
    let mut pending = [PendingEvaluation::EMPTY; B];
    let mut batch_moves = [Move::EMPTY; B * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut batch_priors = [0.0f32; B * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut path_nodes = [INVALID_NODE; B * (MAX_SEARCH_DEPTH + 1)];
    let mut path_edges = [INVALID_EDGE; B * MAX_SEARCH_DEPTH];
    let mut workspace = BatchSearchWorkspace::new(
        &mut requests, &mut wdls, &mut pending, &mut batch_moves, &mut batch_priors,
        &mut path_nodes, &mut path_edges,
    )
    .unwrap();
    let mut backend = CountingBatch::default();
    let mut adjudicator = NoAdjudicator;
    let mut game = Game::initial();

    let result = engine
        .search_batched(&mut game, &mut backend, &mut adjudicator, 32, &mut workspace)
        .unwrap();
    assert_eq!(result.stop_reason, Some(russian_draughts_engine::SearchStopReason::EdgeCapacity));
    assert!(result.stats.simulations > 0);
    assert!(result.stats.simulations < 32);
    for id in 0..engine.node_len() as u32 {
        assert_eq!(engine.node(id).flags & russian_draughts_engine::NODE_EVALUATING, 0);
    }
}
