use russian_draughts_engine::{
    apply_move, generate_moves, run_self_play, BatchAsEvaluator, BatchEvaluationRequest,
    BatchEvaluator, CacheEpoch, EvalBucket, EvaluationError, EvaluationState, Game, MctsConfig,
    MctsEdge, MctsEngine, MctsNode, MctsScratch, Move, NoAdjudicator, PolicyTarget, Position,
    SelfPlayBuffer, SelfPlayConfig, SelfPlayOutcome, SelfPlayStopReason, Side, TrainingSample,
    TtBucket, Wdl, DEFAULT_MOVE_BUFFER_CAPACITY,
};

struct UniformBatch;

impl BatchEvaluator for UniformBatch {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x4241_5443_485F_554E, 1)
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
        let mut r = 0usize;
        while r < requests.len() {
            let req = requests[r];
            let start = req.move_offset as usize;
            let end = start + req.move_count as usize;
            if end > legal_moves.len() || end > priors.len() || req.move_count == 0 {
                return Err(EvaluationError::InvalidOutput);
            }
            let p = 1.0 / req.move_count as f32;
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
fn evaluation_state_exports_recent_exact_history() {
    let mut game = Game::initial();
    let initial = game.position();
    let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let len = generate_moves(game.position(), &mut moves);
    assert!(len > 0);
    game.play(moves[0]);

    let state = EvaluationState::from_game(&game);
    assert_eq!(state.position(), game.position());
    assert_eq!(state.history_len, 2);
    assert_eq!(state.history[1].to_position(), initial);
    assert_eq!(state.current_repetitions, 1);
}

#[test]
fn batch_backend_can_drive_current_mcts_without_changing_network_contract() {
    let mut nodes = [MctsNode::EMPTY; 128];
    let mut edges = [MctsEdge::EMPTY; 1024];
    let mut tt = [TtBucket::EMPTY; 64];
    let mut eval = [EvalBucket::EMPTY; 64];
    let mut policy = [0.0f32; 2048];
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
    let mut game = Game::initial();
    let mut backend = UniformBatch;
    let mut evaluator = BatchAsEvaluator::new(&mut backend);
    let mut adjudicator = NoAdjudicator;
    let result = engine
        .search(&mut game, &mut evaluator, &mut adjudicator, 16)
        .unwrap();
    assert_eq!(result.stats.simulations, 16);
    assert_eq!(engine.node(result.root).visits, 16);
}

fn forced_capture_to_terminal_position() -> Position {
    let mut white = 0u8;
    while white < 32 {
        let mut black = 0u8;
        while black < 32 {
            if white != black {
                let pos = Position {
                    white: 1u32 << white,
                    black: 1u32 << black,
                    kings: 0,
                    side_to_move: Side::White,
                };
                let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
                let len = generate_moves(pos, &mut moves);
                if len == 1 && moves[0].is_capture() {
                    let child = apply_move(pos, moves[0]);
                    if child.black == 0 {
                        return pos;
                    }
                }
            }
            black += 1;
        }
        white += 1;
    }
    panic!("expected at least one forced one-capture terminal fixture");
}

#[test]
fn self_play_records_exact_move_policy_and_final_value_without_heap_buffers() {
    let mut nodes = [MctsNode::EMPTY; 128];
    let mut edges = [MctsEdge::EMPTY; 1024];
    let mut tt = [TtBucket::EMPTY; 64];
    let mut eval = [EvalBucket::EMPTY; 64];
    let mut policy_cache = [0.0f32; 2048];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy_cache,
        &mut scratch,
        MctsConfig::default(),
    );

    let mut sample_storage = [TrainingSample::EMPTY; 8];
    let mut target_storage = [PolicyTarget::EMPTY; 64];
    let mut buffer = SelfPlayBuffer::new(&mut sample_storage, &mut target_storage);
    let mut game = Game::new(forced_capture_to_terminal_position());
    let mut backend = UniformBatch;
    let mut evaluator = BatchAsEvaluator::new(&mut backend);
    let mut adjudicator = NoAdjudicator;

    let result = run_self_play(
        &mut engine,
        &mut game,
        &mut evaluator,
        &mut adjudicator,
        &mut buffer,
        SelfPlayConfig {
            simulations_per_move: 8,
            temperature: 0.0,
            temperature_plies: 0,
            max_plies: 4,
            root_dirichlet_alpha: 0.3,
            root_noise_fraction: 0.0,
            seed: 7,
        },
    )
    .unwrap();

    assert_eq!(result.stop_reason, SelfPlayStopReason::Completed);
    assert_eq!(result.outcome, Some(SelfPlayOutcome::Win(Side::White)));
    assert_eq!(buffer.sample_len(), 1);
    assert_eq!(buffer.policy_len(), 1);
    let sample = buffer.samples()[0];
    let target = buffer.policies()[0];
    assert_eq!(sample.value, 1);
    assert_eq!(sample.policy_len, 1);
    assert_eq!(sample.selected, target.mv);
    assert!(target.visits > 0);
    assert_ne!(
        sample.policy_flags & russian_draughts_engine::TRAINING_FLAG_BOARD_POLICY_VALID,
        0
    );
}

#[test]
fn batched_self_play_uses_true_multi_leaf_backend_and_records_training_targets() {
    use russian_draughts_engine::{
        run_self_play_batched, BatchSearchWorkspace, PendingEvaluation, INVALID_EDGE, INVALID_NODE,
        MAX_SEARCH_DEPTH,
    };

    const BATCH: usize = 4;
    let mut nodes = [MctsNode::EMPTY; 512];
    let mut edges = [MctsEdge::EMPTY; 4096];
    let mut tt = [TtBucket::EMPTY; 128];
    let mut eval = [EvalBucket::EMPTY; 128];
    let mut policy_cache = [0.0f32; 8192];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy_cache,
        &mut scratch,
        MctsConfig::default(),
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

    let mut sample_storage = [TrainingSample::EMPTY; 8];
    let mut target_storage = [PolicyTarget::EMPTY; 64];
    let mut buffer = SelfPlayBuffer::new(&mut sample_storage, &mut target_storage);
    let mut game = Game::new(forced_capture_to_terminal_position());
    let mut backend = UniformBatch;
    let mut adjudicator = NoAdjudicator;

    let result = run_self_play_batched(
        &mut engine,
        &mut game,
        &mut backend,
        &mut adjudicator,
        &mut buffer,
        &mut workspace,
        SelfPlayConfig {
            simulations_per_move: 8,
            temperature: 0.0,
            temperature_plies: 0,
            max_plies: 4,
            root_dirichlet_alpha: 0.3,
            root_noise_fraction: 0.0,
            seed: 11,
        },
    )
    .unwrap();

    assert_eq!(result.stop_reason, SelfPlayStopReason::Completed);
    assert_eq!(result.outcome, Some(SelfPlayOutcome::Win(Side::White)));
    assert_eq!(buffer.sample_len(), 1);
    assert_eq!(buffer.samples()[0].value, 1);
    assert_eq!(buffer.samples()[0].policy_len, 1);
}

#[test]
fn self_play_rejects_one_simulation_zero_visit_policy_budget() {
    let mut nodes = [MctsNode::EMPTY; 128];
    let mut edges = [MctsEdge::EMPTY; 1024];
    let mut tt = [TtBucket::EMPTY; 64];
    let mut eval = [EvalBucket::EMPTY; 64];
    let mut policy_cache = [0.0f32; 2048];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy_cache,
        &mut scratch,
        MctsConfig::default(),
    );
    let mut sample_storage = [TrainingSample::EMPTY; 8];
    let mut target_storage = [PolicyTarget::EMPTY; 64];
    let mut buffer = SelfPlayBuffer::new(&mut sample_storage, &mut target_storage);
    let mut game = Game::new(forced_capture_to_terminal_position());
    let mut backend = UniformBatch;
    let mut evaluator = BatchAsEvaluator::new(&mut backend);
    let mut adjudicator = NoAdjudicator;

    let err = run_self_play(
        &mut engine,
        &mut game,
        &mut evaluator,
        &mut adjudicator,
        &mut buffer,
        SelfPlayConfig {
            simulations_per_move: 1,
            temperature: 0.0,
            temperature_plies: 0,
            max_plies: 4,
            root_dirichlet_alpha: 0.3,
            root_noise_fraction: 0.0,
            seed: 17,
        },
    )
    .unwrap_err();
    assert_eq!(err, russian_draughts_engine::SelfPlayError::InvalidConfig);
    assert_eq!(buffer.sample_len(), 0);
    assert_eq!(buffer.policy_len(), 0);
}

#[test]
fn batched_self_play_also_rejects_one_simulation_budget() {
    use russian_draughts_engine::{
        run_self_play_batched, BatchSearchWorkspace, PendingEvaluation, INVALID_EDGE, INVALID_NODE,
        MAX_SEARCH_DEPTH,
    };
    const BATCH: usize = 2;
    let mut nodes = [MctsNode::EMPTY; 128];
    let mut edges = [MctsEdge::EMPTY; 1024];
    let mut tt = [TtBucket::EMPTY; 64];
    let mut eval = [EvalBucket::EMPTY; 64];
    let mut policy_cache = [0.0f32; 2048];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy_cache,
        &mut scratch,
        MctsConfig::default(),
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
    let mut sample_storage = [TrainingSample::EMPTY; 8];
    let mut target_storage = [PolicyTarget::EMPTY; 64];
    let mut buffer = SelfPlayBuffer::new(&mut sample_storage, &mut target_storage);
    let mut game = Game::new(forced_capture_to_terminal_position());
    let mut backend = UniformBatch;
    let mut adjudicator = NoAdjudicator;

    let err = run_self_play_batched(
        &mut engine,
        &mut game,
        &mut backend,
        &mut adjudicator,
        &mut buffer,
        &mut workspace,
        SelfPlayConfig {
            simulations_per_move: 1,
            temperature: 0.0,
            temperature_plies: 0,
            max_plies: 4,
            root_dirichlet_alpha: 0.3,
            root_noise_fraction: 0.0,
            seed: 19,
        },
    )
    .unwrap_err();
    assert_eq!(err, russian_draughts_engine::SelfPlayError::InvalidConfig);
    assert_eq!(buffer.sample_len(), 0);
}

#[test]
fn fresh_graph_self_play_keeps_exact_per_root_budget_and_reuses_only_eval_cache() {
    use russian_draughts_engine::{
        run_self_play_batched, BatchSearchWorkspace, PendingEvaluation, INVALID_EDGE, INVALID_NODE,
        MAX_SEARCH_DEPTH,
    };

    const BATCH: usize = 4;
    let mut nodes = [MctsNode::EMPTY; 1024];
    let mut edges = [MctsEdge::EMPTY; 8192];
    let mut tt = [TtBucket::EMPTY; 256];
    let mut eval = [EvalBucket::EMPTY; 256];
    let mut policy_cache = [0.0f32; 16384];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy_cache,
        &mut scratch,
        MctsConfig::default(),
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

    let mut sample_storage = [TrainingSample::EMPTY; 4];
    let mut target_storage = [PolicyTarget::EMPTY; 1024];
    let mut buffer = SelfPlayBuffer::new(&mut sample_storage, &mut target_storage);
    let mut game = Game::initial();
    let mut backend = UniformBatch;
    let mut adjudicator = NoAdjudicator;

    let result = run_self_play_batched(
        &mut engine,
        &mut game,
        &mut backend,
        &mut adjudicator,
        &mut buffer,
        &mut workspace,
        SelfPlayConfig {
            simulations_per_move: 16,
            temperature: 0.0,
            temperature_plies: 0,
            max_plies: 2,
            root_dirichlet_alpha: 0.3,
            root_noise_fraction: 0.0,
            seed: 0x191,
        },
    )
    .unwrap();

    assert_eq!(result.stop_reason, SelfPlayStopReason::MaxPlies);
    assert_eq!(result.plies, 2);
    assert_eq!(result.samples_added, 2);
    assert_eq!(result.stats.searches, 2);
    assert_eq!(result.stats.simulations, 32);
    // Every fresh 16-simulation root spends one simulation expanding/evaluating
    // the root, leaving exactly 15 visits on root actions.
    assert_eq!(result.stats.root_edge_visits, 30);
    // Cross-root reuse is allowed only through the exact evaluation cache.
    assert!(result.stats.eval_cache_hits > 0);
}

struct SplitPrior;

impl BatchEvaluator for SplitPrior {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(42, 1)
    }

    fn evaluate_batch(
        &mut self, requests: &[BatchEvaluationRequest], moves: &[Move],
        priors: &mut [f32], wdls: &mut [Wdl],
    ) -> Result<(), EvaluationError> {
        UniformBatch.evaluate_batch(requests, moves, priors, wdls)?;
        for req in requests {
            if req.move_count >= 2 {
                let a = req.move_offset as usize;
                let b = a + 1;
                priors[a..a + req.move_count as usize].fill(0.0);
                let preferred = if moves[a].order_key() < moves[b].order_key() { a } else { b };
                priors[preferred] = 0.55;
                priors[a + b - preferred] = 0.45;
            }
        }
        Ok(())
    }
}

#[test]
fn greedy_selfplay_breaks_visit_ties_by_clean_prior_like_arena() {
    let mut nodes = [MctsNode::EMPTY; 128];
    let mut edges = [MctsEdge::EMPTY; 1024];
    let mut tt = [TtBucket::EMPTY; 64];
    let mut eval = [EvalBucket::EMPTY; 64];
    let mut policy_cache = [0.0f32; 2048];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy_cache,
        &mut scratch,
        MctsConfig::default(),
    );

    let mut sample_storage = [TrainingSample::EMPTY; 8];
    let mut target_storage = [PolicyTarget::EMPTY; 64];
    let mut buffer = SelfPlayBuffer::new(&mut sample_storage, &mut target_storage);
    let mut game = Game::initial();
    let mut backend = SplitPrior;
    let mut evaluator = BatchAsEvaluator::new(&mut backend);
    run_self_play(&mut engine, &mut game, &mut evaluator, &mut NoAdjudicator, &mut buffer,
        SelfPlayConfig {
            simulations_per_move: 3, max_plies: 1, temperature_plies: 0,
            root_noise_fraction: 0.0, ..SelfPlayConfig::default()
        }).unwrap();
    let p = buffer.policies();
    assert_eq!((p[0].visits, p[1].visits), (1, 1));
    let preferred = if p[0].mv.order_key() < p[1].mv.order_key() { 0 } else { 1 };
    assert_eq!(buffer.samples()[0].selected, p[preferred].mv);
}
