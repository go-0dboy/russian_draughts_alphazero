use russian_draughts_engine::{
    generate_moves, Adjudicator, AutomaticDrawReason, CacheEpoch, EndgameAdjudication,
    EvalBucket, EvaluationError, Evaluator, Game,
    GameResult, GameStatus, MctsConfig, MctsEdge, MctsEngine, MctsNode, MctsScratch,
    Move, NoAdjudicator, Position, SearchDecision, SearchOutcome, SearchStopReason, Side,
    TtBucket, UniformEvaluator, Wdl, DEFAULT_MOVE_BUFFER_CAPACITY,
};

const NODES: usize = 512;
const EDGES: usize = 4096;
const TT_BUCKETS: usize = 256;
const EVAL_BUCKETS: usize = 128;
const POLICY_VALUES: usize = 8192;

fn engine<'a>(
    nodes: &'a mut [MctsNode; NODES],
    edges: &'a mut [MctsEdge; EDGES],
    tt: &'a mut [TtBucket; TT_BUCKETS],
    eval: &'a mut [EvalBucket; EVAL_BUCKETS],
    policy: &'a mut [f32; POLICY_VALUES],
    scratch: &'a mut MctsScratch,
) -> MctsEngine<'a> {
    MctsEngine::new(
        nodes,
        edges,
        tt,
        eval,
        policy,
        scratch,
        MctsConfig {
            cpuct: 1.5,
            max_depth: 128,
            ..MctsConfig::default()
        },
    )
}

#[test]
fn game_make_unmake_restores_exact_search_state() {
    let mut game = Game::initial();
    let before_position = game.position();
    let before_key = game.search_key();
    let before_hash = game.search_hash();
    let before_history_len = game.history().len();
    let before_context = game.history().repetition_context();

    let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let len = generate_moves(game.position(), &mut moves);
    assert!(len > 0);
    let undo = game.play_with_undo(moves[0]);
    assert_ne!(game.position(), before_position);
    game.undo(undo);

    assert_eq!(game.position(), before_position);
    assert_eq!(game.search_key(), before_key);
    assert_eq!(game.search_hash(), before_hash);
    assert_eq!(game.history().len(), before_history_len);
    assert_eq!(game.history().repetition_context(), before_context);
}

#[test]
fn puct_search_expands_initial_root_without_mutating_game() {
    let mut nodes = [MctsNode::EMPTY; NODES];
    let mut edges = [MctsEdge::EMPTY; EDGES];
    let mut tt = [TtBucket::EMPTY; TT_BUCKETS];
    let mut eval = [EvalBucket::EMPTY; EVAL_BUCKETS];
    let mut policy = [0.0f32; POLICY_VALUES];
    let mut scratch = MctsScratch::new();
    let mut mcts = engine(&mut nodes, &mut edges, &mut tt, &mut eval, &mut policy, &mut scratch);

    let mut game = Game::initial();
    let exact_before = game.search_key();
    let hash_before = game.search_hash();
    let history_before = game.history().len();
    let mut evaluator = UniformEvaluator;
    let mut adjudicator = NoAdjudicator;

    let result = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 64)
        .unwrap();

    assert_eq!(game.search_key(), exact_before);
    assert_eq!(game.search_hash(), hash_before);
    assert_eq!(game.history().len(), history_before);
    assert_eq!(mcts.node(result.root).visits, 64);
    assert_eq!(mcts.node(result.root).edge_count, 7);
    assert!(result.stats.expansions > 0);

    let chosen = match result.decision {
        SearchDecision::Move(mv) => mv,
        other => panic!("expected a board move, got {other:?}"),
    };
    let mut legal = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let len = generate_moves(game.position(), &mut legal);
    assert!(legal[..len].iter().any(|&m| m == chosen));

    let mut edge_visits = 0u32;
    let mut i = 0usize;
    while i < 7 {
        edge_visits += mcts.root_edge(result.root, i).unwrap().visits;
        i += 1;
    }
    // First simulation expands/evaluates the root. Every later simulation takes
    // exactly one root action.
    assert_eq!(edge_visits, 63);
}

#[test]
fn terminal_root_is_reported_without_fake_move() {
    let mut nodes = [MctsNode::EMPTY; 16];
    let mut edges = [MctsEdge::EMPTY; 64];
    let mut tt = [TtBucket::EMPTY; 8];
    let mut eval = [EvalBucket::EMPTY; 8];
    let mut policy = [0.0f32; 64];
    let mut scratch = MctsScratch::new();
    let mut mcts = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy,
        &mut scratch,
        MctsConfig::default(),
    );

    let p = Position {
        white: 1,
        black: 0,
        kings: 1,
        side_to_move: Side::Black,
    };
    let mut game = Game::new(p);
    let mut evaluator = UniformEvaluator;
    let mut adjudicator = NoAdjudicator;
    let result = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 4)
        .unwrap();
    assert_eq!(result.decision, SearchDecision::Terminal(SearchOutcome::Loss));
    assert_eq!(mcts.node(result.root).edge_count, 0);
}

fn s(name: &str) -> u8 {
    let b = name.as_bytes();
    russian_draughts_engine::square(b[0] - b'a', b[1] - b'1').unwrap()
}

fn find_move(game: &Game, from: &str, to: &str) -> Move {
    let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let len = generate_moves(game.position(), &mut moves);
    moves[..len]
        .iter()
        .copied()
        .find(|m| m.from() == s(from) && m.to() == s(to))
        .unwrap()
}

#[test]
fn claimable_threefold_adds_virtual_draw_action() {
    let bit = |name: &str| 1u32 << s(name);
    // Four kings keep this cycle below the automatic endgame limits.
    // A 1-vs-1 king fixture becomes terminal before the third repetition.
    let p = Position {
        white: bit("a1") | bit("h8"),
        black: bit("c1") | bit("f8"),
        kings: bit("a1") | bit("h8") | bit("c1") | bit("f8"),
        side_to_move: Side::White,
    };
    let mut game = Game::new(p);
    for _ in 0..2 {
        let m = find_move(&game, "a1", "c3");
        game.play(m);
        let m = find_move(&game, "c1", "e3");
        game.play(m);
        let m = find_move(&game, "c3", "a1");
        game.play(m);
        let m = find_move(&game, "e3", "c1");
        game.play(m);
    }
    assert!(game.threefold_claim_available());

    let mut legal = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let legal_count = generate_moves(game.position(), &mut legal);

    let mut nodes = [MctsNode::EMPTY; 32];
    let mut edges = [MctsEdge::EMPTY; 256];
    let mut tt = [TtBucket::EMPTY; 16];
    let mut eval = [EvalBucket::EMPTY; 16];
    let mut policy = [0.0f32; 512];
    let mut scratch = MctsScratch::new();
    let mut mcts = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy,
        &mut scratch,
        MctsConfig::default(),
    );
    let mut evaluator = UniformEvaluator;
    let mut adjudicator = NoAdjudicator;
    let result = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 1)
        .unwrap();

    // A current-position claim already guarantees a draw, so redundant
    // pre-move draw-claim aliases are intentionally suppressed.
    assert_eq!(mcts.node(result.root).edge_count as usize, legal_count + 1);
    let claim = mcts.root_edge(result.root, legal_count).unwrap();
    assert!(claim.is_current_position_draw_claim());
    assert_eq!(claim.prior, 0.0);
}

#[test]
fn automatic_draw_precedes_optional_threefold_claim() {
    let bit = |name: &str| 1u32 << s(name);
    let p = Position {
        white: bit("a1"),
        black: bit("c1"),
        kings: bit("a1") | bit("c1"),
        side_to_move: Side::White,
    };
    let mut game = Game::new(p);

    for _ in 0..2 {
        let m = find_move(&game, "a1", "c3");
        game.play(m);
        let m = find_move(&game, "c1", "e3");
        game.play(m);
        let m = find_move(&game, "c3", "a1");
        game.play(m);
        let m = find_move(&game, "e3", "c1");
        game.play(m);
    }

    assert!(game.threefold_claim_available());
    assert_eq!(
        game.status(),
        GameStatus::Finished(GameResult::Draw(
            AutomaticDrawReason::MaterialUnchangedLimit
        ))
    );

    let mut nodes = [MctsNode::EMPTY; 16];
    let mut edges = [MctsEdge::EMPTY; 64];
    let mut tt = [TtBucket::EMPTY; 8];
    let mut eval = [EvalBucket::EMPTY; 8];
    let mut policy = [0.0f32; 64];
    let mut scratch = MctsScratch::new();
    let mut mcts = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy,
        &mut scratch,
        MctsConfig::default(),
    );
    let mut evaluator = UniformEvaluator;
    let mut adjudicator = NoAdjudicator;
    let result = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 1)
        .unwrap();

    assert_eq!(
        result.decision,
        SearchDecision::Terminal(SearchOutcome::Draw)
    );
    assert_eq!(mcts.node(result.root).edge_count, 0);
}


struct FirstMovePriorEvaluator;

impl Evaluator for FirstMovePriorEvaluator {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x4649_5253_5450_5249, 0)
    }

    fn evaluate(
        &mut self,
        _game: &Game,
        legal_moves: &[Move],
        priors: &mut [f32],
    ) -> Result<Wdl, EvaluationError> {
        if legal_moves.is_empty() || legal_moves.len() != priors.len() {
            return Err(EvaluationError::InvalidOutput);
        }
        let mut i = 0usize;
        while i < priors.len() {
            priors[i] = if i == 0 { 1.0 } else { 0.0 };
            i += 1;
        }
        Ok(Wdl::DRAW)
    }
}

#[test]
fn puct_respects_policy_over_full_generated_moves() {
    let mut nodes = [MctsNode::EMPTY; NODES];
    let mut edges = [MctsEdge::EMPTY; EDGES];
    let mut tt = [TtBucket::EMPTY; TT_BUCKETS];
    let mut eval = [EvalBucket::EMPTY; EVAL_BUCKETS];
    let mut policy = [0.0f32; POLICY_VALUES];
    let mut scratch = MctsScratch::new();
    let mut mcts = engine(&mut nodes, &mut edges, &mut tt, &mut eval, &mut policy, &mut scratch);

    let mut game = Game::initial();
    let mut legal = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let len = generate_moves(game.position(), &mut legal);
    assert_eq!(len, 7);
    let expected = legal[0];

    let mut evaluator = FirstMovePriorEvaluator;
    let mut adjudicator = NoAdjudicator;
    let result = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 16)
        .unwrap();

    assert_eq!(result.decision, SearchDecision::Move(expected));
    assert_eq!(mcts.root_edge(result.root, 0).unwrap().visits, 15);
    let mut i = 1usize;
    while i < len {
        assert_eq!(mcts.root_edge(result.root, i).unwrap().visits, 0);
        i += 1;
    }
}

struct AlwaysLossEvaluator;

impl Evaluator for AlwaysLossEvaluator {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x414C_5741_5953_4C53, 0)
    }

    fn evaluate(
        &mut self,
        _game: &Game,
        legal_moves: &[Move],
        priors: &mut [f32],
    ) -> Result<Wdl, EvaluationError> {
        if legal_moves.is_empty() || legal_moves.len() != priors.len() {
            return Err(EvaluationError::InvalidOutput);
        }
        let p = 1.0 / legal_moves.len() as f32;
        let mut i = 0usize;
        while i < priors.len() {
            priors[i] = p;
            i += 1;
        }
        Ok(Wdl {
            win: 0.0,
            draw: 0.0,
            loss: 1.0,
        })
    }
}

#[test]
fn backup_flips_value_once_per_complete_move() {
    let mut nodes = [MctsNode::EMPTY; NODES];
    let mut edges = [MctsEdge::EMPTY; EDGES];
    let mut tt = [TtBucket::EMPTY; TT_BUCKETS];
    let mut eval = [EvalBucket::EMPTY; EVAL_BUCKETS];
    let mut policy = [0.0f32; POLICY_VALUES];
    let mut scratch = MctsScratch::new();
    let mut mcts = engine(&mut nodes, &mut edges, &mut tt, &mut eval, &mut policy, &mut scratch);

    let mut game = Game::initial();
    let mut evaluator = AlwaysLossEvaluator;
    let mut adjudicator = NoAdjudicator;
    let result = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 2)
        .unwrap();

    // Simulation 1 evaluates the root as -1 for White. Simulation 2 evaluates
    // the child as -1 for Black, therefore the traversed root edge is +1 for White.
    let mut visited = None;
    let mut i = 0usize;
    while i < mcts.node(result.root).edge_count as usize {
        let e = mcts.root_edge(result.root, i).unwrap();
        if e.visits != 0 {
            assert!(visited.is_none());
            visited = Some(*e);
        }
        i += 1;
    }
    let edge = visited.expect("exactly one root edge must be traversed on simulation 2");
    assert_eq!(edge.visits, 1);
    assert_eq!(edge.value_sum, 1.0);
    assert_eq!(mcts.node(result.root).visits, 2);
    assert_eq!(mcts.node(result.root).value_sum, 0.0);
}

#[test]
fn declared_move_can_claim_third_repetition_before_execution() {
    let bit = |name: &str| 1u32 << s(name);
    let p = Position {
        white: bit("a1") | bit("h8"),
        black: bit("c1") | bit("f8"),
        kings: bit("a1") | bit("h8") | bit("c1") | bit("f8"),
        side_to_move: Side::White,
    };
    let mut game = Game::new(p);

    // P0 has occurred twice after the first four moves. Advance to P3 for its
    // second occurrence; Black can now declare e3-c1, which would create P0 #3.
    let sequence = [
        ("a1", "c3"),
        ("c1", "e3"),
        ("c3", "a1"),
        ("e3", "c1"),
        ("a1", "c3"),
        ("c1", "e3"),
        ("c3", "a1"),
    ];
    for (from, to) in sequence {
        let mv = find_move(&game, from, to);
        game.play(mv);
    }

    assert!(!game.threefold_claim_available());
    let declared = find_move(&game, "e3", "c1");
    assert!(game.move_creates_third_repetition(declared));

    let mut legal = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let legal_count = generate_moves(game.position(), &mut legal);
    let pre_claim_count = legal[..legal_count]
        .iter()
        .copied()
        .filter(|&mv| game.move_creates_third_repetition(mv))
        .count();
    assert!(pre_claim_count >= 1);

    let mut nodes = [MctsNode::EMPTY; 64];
    let mut edges = [MctsEdge::EMPTY; 512];
    let mut tt = [TtBucket::EMPTY; 32];
    let mut eval = [EvalBucket::EMPTY; 32];
    let mut policy = [0.0f32; 1024];
    let mut scratch = MctsScratch::new();
    let mut mcts = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy,
        &mut scratch,
        MctsConfig::default(),
    );
    let mut evaluator = UniformEvaluator;
    let mut adjudicator = NoAdjudicator;
    let result = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 1)
        .unwrap();

    assert_eq!(
        mcts.node(result.root).edge_count as usize,
        legal_count + pre_claim_count
    );
    let mut found_declared_claim = false;
    let mut found_normal_move = false;
    let mut i = 0usize;
    while i < mcts.node(result.root).edge_count as usize {
        let edge = mcts.root_edge(result.root, i).unwrap();
        if edge.mv == declared {
            if edge.is_pre_move_draw_claim() {
                found_declared_claim = true;
                assert_eq!(edge.prior, 0.0);
            } else {
                found_normal_move = true;
            }
        }
        i += 1;
    }
    assert!(found_declared_claim);
    assert!(found_normal_move);
}

struct VersionedEvaluator {
    version: u64,
}

impl Evaluator for VersionedEvaluator {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x5645_5253_494F_4E45, self.version)
    }

    fn evaluate(
        &mut self,
        _game: &Game,
        legal_moves: &[Move],
        priors: &mut [f32],
    ) -> Result<Wdl, EvaluationError> {
        if legal_moves.is_empty() || legal_moves.len() != priors.len() {
            return Err(EvaluationError::InvalidOutput);
        }
        let p = 1.0 / legal_moves.len() as f32;
        priors.fill(p);
        Ok(Wdl::DRAW)
    }
}

#[test]
fn evaluator_epoch_change_resets_entire_search_graph() {
    let mut nodes = [MctsNode::EMPTY; NODES];
    let mut edges = [MctsEdge::EMPTY; EDGES];
    let mut tt = [TtBucket::EMPTY; TT_BUCKETS];
    let mut eval = [EvalBucket::EMPTY; EVAL_BUCKETS];
    let mut policy = [0.0f32; POLICY_VALUES];
    let mut scratch = MctsScratch::new();
    let mut mcts = engine(&mut nodes, &mut edges, &mut tt, &mut eval, &mut policy, &mut scratch);
    let mut game = Game::initial();
    let mut evaluator = VersionedEvaluator { version: 1 };
    let mut adjudicator = NoAdjudicator;

    let first = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 8)
        .unwrap();
    assert_eq!(mcts.node(first.root).visits, 8);
    assert!(mcts.node_len() > 1);

    evaluator.version = 2;
    let second = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 1)
        .unwrap();
    assert_eq!(second.root, 0);
    assert_eq!(mcts.node(second.root).visits, 1);
    assert_eq!(mcts.node_len(), 1);
    assert_eq!(second.stats.tt_hits, 0);
    assert_eq!(second.stats.eval_cache_hits, 0);
}

#[test]
fn new_engine_clears_stale_tt_and_policy_handles_in_reused_arrays() {
    let mut nodes = [MctsNode::EMPTY; NODES];
    let mut edges = [MctsEdge::EMPTY; EDGES];
    let mut tt = [TtBucket::EMPTY; TT_BUCKETS];
    let mut eval = [EvalBucket::EMPTY; EVAL_BUCKETS];
    let mut policy = [0.0f32; POLICY_VALUES];
    let mut scratch = MctsScratch::new();
    let mut game = Game::initial();
    let mut evaluator = UniformEvaluator;
    let mut adjudicator = NoAdjudicator;

    {
        let mut first = engine(
            &mut nodes,
            &mut edges,
            &mut tt,
            &mut eval,
            &mut policy,
            &mut scratch,
        );
        let result = first
            .search(&mut game, &mut evaluator, &mut adjudicator, 8)
            .unwrap();
        assert!(first.node_len() > 1);
        assert_eq!(first.node(result.root).visits, 8);
    }

    // Same backing arrays, brand-new engine. Constructor must invalidate every
    // coupled table/arena rather than letting old NodeIds masquerade as new ones.
    let mut second = engine(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy,
        &mut scratch,
    );
    let result = second
        .search(&mut game, &mut evaluator, &mut adjudicator, 1)
        .unwrap();
    assert_eq!(result.root, 0);
    assert_eq!(second.node_len(), 1);
    assert_eq!(result.stats.tt_hits, 0);
    assert_eq!(result.stats.eval_cache_hits, 0);
}

#[test]
fn edge_capacity_returns_partial_search_instead_of_discarding_work() {
    let mut nodes = [MctsNode::EMPTY; 32];
    // Initial root requires exactly seven board-move edges. The next expansion
    // cannot reserve anything, so one successful simulation must be preserved.
    let mut edges = [MctsEdge::EMPTY; 7];
    let mut tt = [TtBucket::EMPTY; 16];
    let mut eval = [EvalBucket::EMPTY; 16];
    let mut policy = [0.0f32; 512];
    let mut scratch = MctsScratch::new();
    let mut mcts = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy,
        &mut scratch,
        MctsConfig::default(),
    );
    let mut game = Game::initial();
    let mut evaluator = UniformEvaluator;
    let mut adjudicator = NoAdjudicator;

    let result = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 8)
        .unwrap();
    assert_eq!(result.stats.simulations, 1);
    assert_eq!(result.stop_reason, Some(SearchStopReason::EdgeCapacity));
    assert_eq!(result.stats.resource_stops, 1);
    assert_eq!(mcts.node(result.root).visits, 1);
}

#[test]
fn depth_limit_evaluates_leaf_and_preserves_search() {
    let mut nodes = [MctsNode::EMPTY; 64];
    let mut edges = [MctsEdge::EMPTY; 512];
    let mut tt = [TtBucket::EMPTY; 32];
    let mut eval = [EvalBucket::EMPTY; 32];
    let mut policy = [0.0f32; 1024];
    let mut scratch = MctsScratch::new();
    let mut mcts = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy,
        &mut scratch,
        MctsConfig {
            cpuct: 1.5,
            max_depth: 1,
            ..MctsConfig::default()
        },
    );
    let mut game = Game::initial();
    let mut evaluator = UniformEvaluator;
    let mut adjudicator = NoAdjudicator;
    let result = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 2)
        .unwrap();

    assert_eq!(result.stats.simulations, 2);
    assert_eq!(result.stats.depth_cutoffs, 1);
    assert_eq!(result.stop_reason, None);
    assert_eq!(mcts.node(result.root).visits, 2);
}

struct TinyPositiveWdlEvaluator;

impl Evaluator for TinyPositiveWdlEvaluator {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x5449_4E59_5744_4C45, 0)
    }

    fn evaluate(
        &mut self,
        _game: &Game,
        legal_moves: &[Move],
        priors: &mut [f32],
    ) -> Result<Wdl, EvaluationError> {
        if legal_moves.is_empty() || legal_moves.len() != priors.len() {
            return Err(EvaluationError::InvalidOutput);
        }
        let tiny = f32::from_bits(1);
        priors.fill(tiny);
        Ok(Wdl {
            win: tiny,
            draw: tiny,
            loss: tiny,
        })
    }
}

#[test]
fn subnormal_wdl_and_priors_normalize_to_finite_values() {
    let mut nodes = [MctsNode::EMPTY; 32];
    let mut edges = [MctsEdge::EMPTY; 256];
    let mut tt = [TtBucket::EMPTY; 16];
    let mut eval = [EvalBucket::EMPTY; 16];
    let mut policy = [0.0f32; 512];
    let mut scratch = MctsScratch::new();
    let mut mcts = MctsEngine::new(
        &mut nodes,
        &mut edges,
        &mut tt,
        &mut eval,
        &mut policy,
        &mut scratch,
        MctsConfig::default(),
    );
    let mut game = Game::initial();
    let mut evaluator = TinyPositiveWdlEvaluator;
    let mut adjudicator = NoAdjudicator;
    let result = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 1)
        .unwrap();
    assert!(result.root_value.is_finite());
    assert_eq!(result.root_value, 0.0);
    let first = mcts.root_edge(result.root, 0).unwrap();
    assert!(first.prior.is_finite());
    assert!(first.prior > 0.0);
}

struct VersionedAdjudicator {
    version: u64,
}

impl Adjudicator for VersionedAdjudicator {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x5645_5253_4144_4A55, self.version)
    }

    fn adjudicate(
        &mut self,
        _game: &Game,
        _reason: EndgameAdjudication,
    ) -> Option<SearchOutcome> {
        None
    }
}

#[test]
fn adjudicator_epoch_change_also_resets_entire_search_graph() {
    let mut nodes = [MctsNode::EMPTY; NODES];
    let mut edges = [MctsEdge::EMPTY; EDGES];
    let mut tt = [TtBucket::EMPTY; TT_BUCKETS];
    let mut eval = [EvalBucket::EMPTY; EVAL_BUCKETS];
    let mut policy = [0.0f32; POLICY_VALUES];
    let mut scratch = MctsScratch::new();
    let mut mcts = engine(&mut nodes, &mut edges, &mut tt, &mut eval, &mut policy, &mut scratch);
    let mut game = Game::initial();
    let mut evaluator = UniformEvaluator;
    let mut adjudicator = VersionedAdjudicator { version: 1 };

    let first = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 4)
        .unwrap();
    assert_eq!(mcts.node(first.root).visits, 4);
    assert!(mcts.node_len() > 1);

    adjudicator.version = 2;
    let second = mcts
        .search(&mut game, &mut evaluator, &mut adjudicator, 1)
        .unwrap();
    assert_eq!(second.root, 0);
    assert_eq!(mcts.node(second.root).visits, 1);
    assert_eq!(mcts.node_len(), 1);
    assert_eq!(second.stats.tt_hits, 0);
}

#[test]
fn root_dirichlet_noise_is_deterministic_and_does_not_mutate_model_priors() {
    fn run(seed: u64) -> ([u32; 7], [f32; 7]) {
        let mut nodes = [MctsNode::EMPTY; NODES];
        let mut edges = [MctsEdge::EMPTY; EDGES];
        let mut tt = [TtBucket::EMPTY; TT_BUCKETS];
        let mut eval = [EvalBucket::EMPTY; EVAL_BUCKETS];
        let mut policy = [0.0f32; POLICY_VALUES];
        let mut scratch = MctsScratch::new();
        let mut mcts = MctsEngine::new(
            &mut nodes,
            &mut edges,
            &mut tt,
            &mut eval,
            &mut policy,
            &mut scratch,
            MctsConfig {
                cpuct: 1.5,
                max_depth: 128,
                root_dirichlet_alpha: 0.3,
                root_noise_fraction: 0.25,
            },
        );
        mcts.reseed_noise(seed);
        let mut game = Game::initial();
        let mut evaluator = UniformEvaluator;
        let mut adjudicator = NoAdjudicator;
        let result = mcts
            .search(&mut game, &mut evaluator, &mut adjudicator, 128)
            .unwrap();

        assert_eq!(mcts.node(result.root).edge_count, 7);
        let mut visits = [0u32; 7];
        let mut priors = [0.0f32; 7];
        let mut i = 0usize;
        while i < 7 {
            let edge = *mcts.root_edge(result.root, i).unwrap();
            visits[i] = edge.visits;
            priors[i] = edge.prior;
            // Root noise is ephemeral. Stored model prior remains exactly uniform.
            assert!((edge.prior - (1.0 / 7.0)).abs() < 1.0e-6);
            i += 1;
        }
        (visits, priors)
    }

    let (v1, p1) = run(0x1234_5678_9ABC_DEF0);
    let (v2, p2) = run(0x1234_5678_9ABC_DEF0);
    assert_eq!(v1, v2);
    assert_eq!(p1, p2);
}

fn transposed_history_games() -> (Game, Game) {
    use russian_draughts_engine::square;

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

    assert_eq!(a.position(), b.position());
    assert_ne!(
        russian_draughts_engine::EvaluationState::from_game(&a).history[1],
        russian_draughts_engine::EvaluationState::from_game(&b).history[1]
    );
    (a, b)
}

struct PreviousPositionEvaluator {
    positive_parent: russian_draughts_engine::PositionKey,
    calls: u32,
}

impl Evaluator for PreviousPositionEvaluator {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x4853_5452_595F_4556, 1)
    }

    fn evaluate(
        &mut self,
        game: &Game,
        legal_moves: &[Move],
        priors: &mut [f32],
    ) -> Result<Wdl, EvaluationError> {
        self.calls += 1;
        if legal_moves.is_empty() || legal_moves.len() != priors.len() {
            return Err(EvaluationError::InvalidOutput);
        }
        let p = 1.0 / legal_moves.len() as f32;
        for prior in priors.iter_mut() {
            *prior = p;
        }
        let state = russian_draughts_engine::EvaluationState::from_game(game);
        if state.history_len > 1 && state.history[1] == self.positive_parent {
            Ok(Wdl { win: 1.0, draw: 0.0, loss: 0.0 })
        } else {
            Ok(Wdl { win: 0.0, draw: 0.0, loss: 1.0 })
        }
    }
}

#[test]
fn evaluation_cache_and_tt_identity_include_ordered_network_history() {
    let (mut a, mut b) = transposed_history_games();
    assert_ne!(a.search_key(), b.search_key());

    let positive_parent = russian_draughts_engine::EvaluationState::from_game(&a).history[1];
    let mut nodes = [MctsNode::EMPTY; NODES];
    let mut edges = [MctsEdge::EMPTY; EDGES];
    let mut tt = [TtBucket::EMPTY; TT_BUCKETS];
    let mut eval = [EvalBucket::EMPTY; EVAL_BUCKETS];
    let mut policy = [0.0f32; POLICY_VALUES];
    let mut scratch = MctsScratch::new();
    let mut mcts = engine(&mut nodes, &mut edges, &mut tt, &mut eval, &mut policy, &mut scratch);
    let mut evaluator = PreviousPositionEvaluator {
        positive_parent,
        calls: 0,
    };
    let mut adjudicator = NoAdjudicator;

    let ra = mcts.search(&mut a, &mut evaluator, &mut adjudicator, 1).unwrap();
    assert_eq!(ra.root_value, 1.0);
    assert_eq!(evaluator.calls, 1);

    // Preserve the NN cache exactly as self-play does between roots. The second
    // state has the same board/rule state but a different ordered NN history and
    // therefore must not reuse A's evaluation or expanded node identity.
    mcts.reset_search_graph();
    let rb = mcts.search(&mut b, &mut evaluator, &mut adjudicator, 1).unwrap();
    assert_eq!(rb.root_value, -1.0);
    assert_eq!(evaluator.calls, 2);
    assert_eq!(rb.stats.eval_cache_hits, 0);
}
