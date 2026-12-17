use crate::game::{Game, GameResult, GameStatus, MAX_GAME_PLIES};
use crate::mcts::{
    Adjudicator, BatchEvaluator, BatchSearchWorkspace, EvaluationState, Evaluator, MctsEngine,
    SearchDecision, SearchError, SearchOutcome, SearchStopReason,
};
use crate::{Move, Side};

pub const TRAINING_VALUE_UNSET: i8 = 2;
/// Board-move visit distribution contains at least one visit and may be used
/// for the neural board-policy loss.
pub const TRAINING_FLAG_BOARD_POLICY_VALID: u16 = 1 << 0;
/// At least one virtual draw-claim action was legal at this root. Its visits are
/// kept outside the board-move policy and must not be folded into move targets.
pub const TRAINING_FLAG_HAS_DRAW_CLAIM: u16 = 1 << 1;

/// Sparse policy target over exact generated full moves. Visit counts are kept
/// losslessly; the trainer can apply temperature/normalization without throwing
/// away MCTS information during self-play.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PolicyTarget {
    pub mv: Move,
    pub visits: u32,
    pub _reserved: u32,
}

impl PolicyTarget {
    pub const EMPTY: Self = Self {
        mv: Move::EMPTY,
        visits: 0,
        _reserved: 0,
    };
}

/// One AlphaZero-style training example. Policy entries live in a caller-owned
/// flat PolicyTarget arena; no Vec/map allocation occurs in self-play.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct TrainingSample {
    pub state: EvaluationState,
    pub selected: Move,
    pub policy_offset: u32,
    pub policy_len: u16,
    /// Explicit training mask. In particular, BOARD_POLICY_VALID is clear when
    /// all search mass went to draw-claim actions, so a trainer must skip the
    /// board-policy loss instead of normalizing an all-zero target.
    pub policy_flags: u16,
    /// Visits spent on virtual draw-claim actions. The NN policy predicts board
    /// moves only, so claim visits are recorded separately rather than encoded as
    /// a fake move.
    pub claim_visits: u32,
    pub root_value: f32,
    /// Final game result from the side-to-move perspective: -1/0/+1. Value 2
    /// means the game was truncated and this sample must not be trained yet.
    pub value: i8,
    pub _padding: [u8; 3],
}

impl TrainingSample {
    pub const EMPTY: Self = Self {
        state: EvaluationState::EMPTY,
        selected: Move::EMPTY,
        policy_offset: 0,
        policy_len: 0,
        policy_flags: 0,
        claim_visits: 0,
        root_value: 0.0,
        value: TRAINING_VALUE_UNSET,
        _padding: [0; 3],
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfPlayBufferError {
    SampleCapacityExceeded,
    PolicyCapacityExceeded,
    PolicyOffsetOverflow,
    /// A training sample must never contain zero total root visits. This is a
    /// defensive invariant in addition to the >=2 self-play simulation budget.
    ZeroVisitPolicy,
}

/// Caller-backed append-only training buffer.
pub struct SelfPlayBuffer<'a> {
    samples: &'a mut [TrainingSample],
    policies: &'a mut [PolicyTarget],
    sample_len: usize,
    policy_len: usize,
}

impl<'a> SelfPlayBuffer<'a> {
    pub fn new(samples: &'a mut [TrainingSample], policies: &'a mut [PolicyTarget]) -> Self {
        Self {
            samples,
            policies,
            sample_len: 0,
            policy_len: 0,
        }
    }

    #[inline(always)]
    pub const fn sample_len(&self) -> usize {
        self.sample_len
    }

    #[inline(always)]
    pub const fn policy_len(&self) -> usize {
        self.policy_len
    }

    #[inline(always)]
    pub fn samples(&self) -> &[TrainingSample] {
        &self.samples[..self.sample_len]
    }

    #[inline(always)]
    pub fn policies(&self) -> &[PolicyTarget] {
        &self.policies[..self.policy_len]
    }

    pub fn clear(&mut self) {
        self.sample_len = 0;
        self.policy_len = 0;
    }

    fn append_root(
        &mut self,
        state: EvaluationState,
        engine: &MctsEngine<'_>,
        root: u32,
        root_value: f32,
    ) -> Result<usize, SelfPlayBufferError> {
        if self.sample_len >= self.samples.len() {
            return Err(SelfPlayBufferError::SampleCapacityExceeded);
        }
        if self.policy_len > u32::MAX as usize {
            return Err(SelfPlayBufferError::PolicyOffsetOverflow);
        }

        let node = *engine.node(root);
        let mut board_moves = 0usize;
        let mut board_visits = 0u32;
        let mut claim_visits = 0u32;
        let mut has_draw_claim = false;
        let mut i = 0usize;
        while i < node.edge_count as usize {
            let edge = engine.root_edge(root, i).expect("root edge range must be valid");
            if edge.is_draw_claim() {
                has_draw_claim = true;
                claim_visits = claim_visits.saturating_add(edge.visits);
            } else {
                board_moves += 1;
                board_visits = board_visits.saturating_add(edge.visits);
            }
            i += 1;
        }
        if board_visits.saturating_add(claim_visits) == 0 {
            return Err(SelfPlayBufferError::ZeroVisitPolicy);
        }

        if self.policy_len + board_moves > self.policies.len() {
            return Err(SelfPlayBufferError::PolicyCapacityExceeded);
        }
        if board_moves > u16::MAX as usize {
            return Err(SelfPlayBufferError::PolicyCapacityExceeded);
        }

        let offset = self.policy_len;
        i = 0;
        while i < node.edge_count as usize {
            let edge = *engine.root_edge(root, i).expect("root edge range must be valid");
            if !edge.is_draw_claim() {
                self.policies[self.policy_len] = PolicyTarget {
                    mv: edge.mv,
                    visits: edge.visits,
                    _reserved: 0,
                };
                self.policy_len += 1;
            }
            i += 1;
        }

        let sample_index = self.sample_len;
        let mut policy_flags = 0u16;
        if board_visits != 0 {
            policy_flags |= TRAINING_FLAG_BOARD_POLICY_VALID;
        }
        if has_draw_claim {
            policy_flags |= TRAINING_FLAG_HAS_DRAW_CLAIM;
        }
        self.samples[sample_index] = TrainingSample {
            state,
            selected: Move::EMPTY,
            policy_offset: offset as u32,
            policy_len: board_moves as u16,
            policy_flags,
            claim_visits,
            root_value,
            value: TRAINING_VALUE_UNSET,
            _padding: [0; 3],
        };
        self.sample_len += 1;
        Ok(sample_index)
    }

    #[inline]
    fn set_selected(&mut self, sample_index: usize, mv: Move) {
        self.samples[sample_index].selected = mv;
    }

    fn assign_outcome(&mut self, start_sample: usize, outcome: SelfPlayOutcome) {
        let mut i = start_sample;
        while i < self.sample_len {
            let side = self.samples[i].state.position().side_to_move;
            self.samples[i].value = match outcome {
                SelfPlayOutcome::Draw => 0,
                SelfPlayOutcome::Win(winner) => {
                    if winner == side { 1 } else { -1 }
                }
            };
            i += 1;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelfPlayConfig {
    pub simulations_per_move: u32,
    /// Temperature used for early moves. 1.0 samples proportional to visits;
    /// 0.0 chooses the most visited action.
    pub temperature: f32,
    pub temperature_plies: u16,
    pub max_plies: u16,
    pub root_dirichlet_alpha: f32,
    pub root_noise_fraction: f32,
    pub seed: u64,
}

impl Default for SelfPlayConfig {
    fn default() -> Self {
        Self {
            simulations_per_move: 800,
            temperature: 1.0,
            temperature_plies: 20,
            max_plies: MAX_GAME_PLIES as u16,
            root_dirichlet_alpha: 0.3,
            root_noise_fraction: 0.25,
            seed: 0x53E1_F11A_7E00_0001,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfPlayOutcome {
    Win(Side),
    Draw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfPlayStopReason {
    Completed,
    MaxPlies,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SelfPlayStats {
    /// Number of completed MCTS searches that contributed to this game result.
    pub searches: u32,
    /// Successful simulations reported by those searches.
    pub simulations: u64,
    /// Exact transposition-table hits/misses observed by those searches.
    pub tt_hits: u64,
    pub tt_misses: u64,
    /// Exact neural-evaluation cache hits/misses observed by those searches.
    pub eval_cache_hits: u64,
    pub eval_cache_misses: u64,
    /// Sum of visits written to root actions. With a fresh graph this is the
    /// actual policy-search work represented by the generated targets.
    pub root_edge_visits: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelfPlayResult {
    pub outcome: Option<SelfPlayOutcome>,
    pub stop_reason: SelfPlayStopReason,
    pub plies: u16,
    pub samples_added: u32,
    pub policy_targets_added: u32,
    pub stats: SelfPlayStats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfPlayError {
    Search(SearchError),
    Buffer(SelfPlayBufferError),
    IncompleteSearch(SearchStopReason),
    InvalidConfig,
}

impl From<SearchError> for SelfPlayError {
    fn from(value: SearchError) -> Self {
        Self::Search(value)
    }
}

impl From<SelfPlayBufferError> for SelfPlayError {
    fn from(value: SelfPlayBufferError) -> Self {
        Self::Buffer(value)
    }
}

#[derive(Debug, Clone, Copy)]
struct SelfPlayRng {
    state: u64,
}

impl SelfPlayRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0xD1B5_4A32_D192_ED03 } else { seed },
        }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline(always)]
    fn unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) * (1.0 / 9007199254740992.0)
    }
}

fn decision_from_edge(edge: crate::mcts::MctsEdge) -> SearchDecision {
    if edge.is_current_position_draw_claim() {
        SearchDecision::ClaimDraw
    } else if edge.is_pre_move_draw_claim() {
        SearchDecision::ClaimDrawByMove(edge.mv)
    } else {
        SearchDecision::Move(edge.mv)
    }
}

fn sample_root_action(
    engine: &MctsEngine<'_>,
    root: u32,
    temperature: f32,
    rng: &mut SelfPlayRng,
) -> Result<SearchDecision, SelfPlayError> {
    let node = *engine.node(root);
    if node.edge_count == 0 {
        return Err(SelfPlayError::Search(SearchError::NoRootAction));
    }

    if temperature <= 1.0e-6 {
        let mut best = *engine.root_edge(root, 0).expect("expanded root must have edge 0");
        let mut i = 1usize;
        while i < node.edge_count as usize {
            let edge = *engine.root_edge(root, i).expect("root edge index must be valid");
            if edge.visits > best.visits
                || (edge.visits == best.visits && edge.mv.order_key() > best.mv.order_key())
            {
                best = edge;
            }
            i += 1;
        }
        return Ok(decision_from_edge(best));
    }

    let mut max_visits = 0u32;
    let mut i = 0usize;
    while i < node.edge_count as usize {
        max_visits = max_visits.max(engine.root_edge(root, i).expect("root edge index must be valid").visits);
        i += 1;
    }
    if max_visits == 0 {
        // A one-simulation search only expands the root and therefore has no
        // edge visits. Fall back to the highest model prior deterministically.
        let mut best = *engine.root_edge(root, 0).expect("expanded root must have edge 0");
        i = 1;
        while i < node.edge_count as usize {
            let edge = *engine.root_edge(root, i).expect("root edge index must be valid");
            if edge.prior > best.prior {
                best = edge;
            }
            i += 1;
        }
        return Ok(decision_from_edge(best));
    }

    // Scale by max_visits before exponentiation. This is algebraically
    // equivalent after normalization but cannot overflow for small temperatures.
    let inv_t = 1.0 / temperature as f64;
    let inv_max = 1.0 / max_visits as f64;
    let mut total = 0.0f64;
    i = 0;
    while i < node.edge_count as usize {
        let visits = engine.root_edge(root, i).expect("root edge index must be valid").visits;
        if visits != 0 {
            total += (visits as f64 * inv_max).powf(inv_t);
        }
        i += 1;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(SelfPlayError::InvalidConfig);
    }

    let target = rng.unit() * total;
    let mut acc = 0.0f64;
    i = 0;
    while i < node.edge_count as usize {
        let edge = *engine.root_edge(root, i).expect("root edge index must be valid");
        if edge.visits != 0 {
            acc += (edge.visits as f64 * inv_max).powf(inv_t);
            if target <= acc {
                return Ok(decision_from_edge(edge));
            }
        }
        i += 1;
    }
    Ok(decision_from_edge(*engine.root_edge(root, node.edge_count as usize - 1).expect("last root edge must exist")))
}

#[inline]
fn accumulate_search_stats(
    stats: &mut SelfPlayStats,
    engine: &MctsEngine<'_>,
    search: &crate::mcts::SearchResult,
) {
    stats.searches = stats.searches.saturating_add(1);
    stats.simulations = stats.simulations.saturating_add(search.stats.simulations as u64);
    stats.tt_hits = stats.tt_hits.saturating_add(search.stats.tt_hits as u64);
    stats.tt_misses = stats.tt_misses.saturating_add(search.stats.tt_misses as u64);
    stats.eval_cache_hits = stats
        .eval_cache_hits
        .saturating_add(search.stats.eval_cache_hits as u64);
    stats.eval_cache_misses = stats
        .eval_cache_misses
        .saturating_add(search.stats.eval_cache_misses as u64);

    let node = *engine.node(search.root);
    let mut i = 0usize;
    while i < node.edge_count as usize {
        if let Some(edge) = engine.root_edge(search.root, i) {
            stats.root_edge_visits = stats.root_edge_visits.saturating_add(edge.visits as u64);
        }
        i += 1;
    }
}

fn outcome_from_status<A: Adjudicator>(
    game: &Game,
    status: GameStatus,
    adjudicator: &mut A,
) -> Result<Option<SelfPlayOutcome>, SelfPlayError> {
    match status {
        GameStatus::Finished(GameResult::Win(side)) => Ok(Some(SelfPlayOutcome::Win(side))),
        GameStatus::Finished(GameResult::Draw(_)) => Ok(Some(SelfPlayOutcome::Draw)),
        GameStatus::NeedsAdjudication(reason) => {
            let outcome = adjudicator
                .adjudicate(game, reason)
                .ok_or(SelfPlayError::Search(SearchError::AdjudicationRequired(reason)))?;
            let side = game.position().side_to_move;
            Ok(Some(match outcome {
                SearchOutcome::Draw => SelfPlayOutcome::Draw,
                SearchOutcome::Win => SelfPlayOutcome::Win(side),
                SearchOutcome::Loss => SelfPlayOutcome::Win(side.opposite()),
            }))
        }
        GameStatus::Ongoing | GameStatus::ClaimableDraw(_) => Ok(None),
    }
}

/// Play one complete self-play game using fresh MCTS visit statistics at every
/// played move while retaining the model-evaluation cache across moves.
///
/// This separation is deliberate: training policy targets are based on exactly
/// `simulations_per_move` for the current root, while repeated NN evaluations
/// can still be reused. Dirichlet noise is root-local and never stored in edges.
pub fn run_self_play<E: Evaluator, A: Adjudicator>(
    engine: &mut MctsEngine<'_>,
    game: &mut Game,
    evaluator: &mut E,
    adjudicator: &mut A,
    buffer: &mut SelfPlayBuffer<'_>,
    config: SelfPlayConfig,
) -> Result<SelfPlayResult, SelfPlayError> {
    if config.simulations_per_move < 2
        || !config.temperature.is_finite()
        || config.temperature < 0.0
        || !config.root_dirichlet_alpha.is_finite()
        || config.root_dirichlet_alpha <= 0.0
        || !config.root_noise_fraction.is_finite()
        || !(0.0..=1.0).contains(&config.root_noise_fraction)
        || config.max_plies == 0
        || config.max_plies as usize > MAX_GAME_PLIES
    {
        return Err(SelfPlayError::InvalidConfig);
    }

    let start_samples = buffer.sample_len();
    let start_policies = buffer.policy_len();
    let original_mcts_config = engine.config();
    let mut search_config = original_mcts_config;
    search_config.root_dirichlet_alpha = config.root_dirichlet_alpha;
    search_config.root_noise_fraction = config.root_noise_fraction;
    engine.set_config(search_config);
    engine.reseed_noise(config.seed ^ 0xA076_1D64_78BD_642F);
    let mut rng = SelfPlayRng::new(config.seed ^ 0xE703_7ED1_A0B4_28DB);
    let mut selfplay_stats = SelfPlayStats::default();

    let result = (|| {
        let mut ply = 0u16;
        loop {
            if let Some(outcome) = outcome_from_status(game, game.status(), adjudicator)? {
                buffer.assign_outcome(start_samples, outcome);
                return Ok(SelfPlayResult {
                    outcome: Some(outcome),
                    stop_reason: SelfPlayStopReason::Completed,
                    plies: ply,
                    samples_added: (buffer.sample_len() - start_samples) as u32,
                    policy_targets_added: (buffer.policy_len() - start_policies) as u32,
                    stats: selfplay_stats,
                });
            }
            if ply >= config.max_plies || game.history().remaining_capacity() == 0 {
                return Ok(SelfPlayResult {
                    outcome: None,
                    stop_reason: SelfPlayStopReason::MaxPlies,
                    plies: ply,
                    samples_added: (buffer.sample_len() - start_samples) as u32,
                    policy_targets_added: (buffer.policy_len() - start_policies) as u32,
                    stats: selfplay_stats,
                });
            }

            // Fresh root statistics make every stored policy target comparable
            // across moves/games. Model evaluation cache remains valid/reused.
            engine.reset_search_graph();
            let search = engine.search(
                game,
                evaluator,
                adjudicator,
                config.simulations_per_move,
            )?;
            if let Some(reason) = search.stop_reason {
                return Err(SelfPlayError::IncompleteSearch(reason));
            }
            accumulate_search_stats(&mut selfplay_stats, engine, &search);
            if let SearchDecision::Terminal(outcome) = search.decision {
                let side = game.position().side_to_move;
                let final_outcome = match outcome {
                    SearchOutcome::Draw => SelfPlayOutcome::Draw,
                    SearchOutcome::Win => SelfPlayOutcome::Win(side),
                    SearchOutcome::Loss => SelfPlayOutcome::Win(side.opposite()),
                };
                buffer.assign_outcome(start_samples, final_outcome);
                return Ok(SelfPlayResult {
                    outcome: Some(final_outcome),
                    stop_reason: SelfPlayStopReason::Completed,
                    plies: ply,
                    samples_added: (buffer.sample_len() - start_samples) as u32,
                    policy_targets_added: (buffer.policy_len() - start_policies) as u32,
                    stats: selfplay_stats,
                });
            }

            let sample_index = buffer.append_root(
                EvaluationState::from_game(game),
                engine,
                search.root,
                search.root_value,
            )?;
            let temperature = if ply < config.temperature_plies {
                config.temperature
            } else {
                0.0
            };
            match sample_root_action(engine, search.root, temperature, &mut rng)? {
                SearchDecision::Move(mv) => {
                    buffer.set_selected(sample_index, mv);
                    game.play(mv);
                    ply += 1;
                }
                SearchDecision::ClaimDraw | SearchDecision::ClaimDrawByMove(_) => {
                    buffer.assign_outcome(start_samples, SelfPlayOutcome::Draw);
                    return Ok(SelfPlayResult {
                        outcome: Some(SelfPlayOutcome::Draw),
                        stop_reason: SelfPlayStopReason::Completed,
                        plies: ply,
                        samples_added: (buffer.sample_len() - start_samples) as u32,
                        policy_targets_added: (buffer.policy_len() - start_policies) as u32,
                        stats: selfplay_stats,
                    });
                }
                SearchDecision::Terminal(outcome) => {
                    let side = game.position().side_to_move;
                    let final_outcome = match outcome {
                        SearchOutcome::Draw => SelfPlayOutcome::Draw,
                        SearchOutcome::Win => SelfPlayOutcome::Win(side),
                        SearchOutcome::Loss => SelfPlayOutcome::Win(side.opposite()),
                    };
                    buffer.assign_outcome(start_samples, final_outcome);
                    return Ok(SelfPlayResult {
                        outcome: Some(final_outcome),
                        stop_reason: SelfPlayStopReason::Completed,
                        plies: ply,
                        samples_added: (buffer.sample_len() - start_samples) as u32,
                        policy_targets_added: (buffer.policy_len() - start_policies) as u32,
                        stats: selfplay_stats,
                    });
                }
            }
        }
    })();

    engine.set_config(original_mcts_config);
    result
}


/// Batched counterpart of `run_self_play`. The game semantics and training
/// targets are identical, but each MCTS call collects multiple independent
/// pending leaves and submits them through one `BatchEvaluator` invocation.
/// This is the intended path for GPU/NPU inference during large self-play runs.
pub fn run_self_play_batched<B: BatchEvaluator, A: Adjudicator>(
    engine: &mut MctsEngine<'_>,
    game: &mut Game,
    evaluator: &mut B,
    adjudicator: &mut A,
    buffer: &mut SelfPlayBuffer<'_>,
    batch_workspace: &mut BatchSearchWorkspace<'_>,
    config: SelfPlayConfig,
) -> Result<SelfPlayResult, SelfPlayError> {
    if config.simulations_per_move < 2
        || !config.temperature.is_finite()
        || config.temperature < 0.0
        || !config.root_dirichlet_alpha.is_finite()
        || config.root_dirichlet_alpha <= 0.0
        || !config.root_noise_fraction.is_finite()
        || !(0.0..=1.0).contains(&config.root_noise_fraction)
        || config.max_plies == 0
        || config.max_plies as usize > MAX_GAME_PLIES
    {
        return Err(SelfPlayError::InvalidConfig);
    }

    let start_samples = buffer.sample_len();
    let start_policies = buffer.policy_len();
    let original_mcts_config = engine.config();
    let mut search_config = original_mcts_config;
    search_config.root_dirichlet_alpha = config.root_dirichlet_alpha;
    search_config.root_noise_fraction = config.root_noise_fraction;
    engine.set_config(search_config);
    engine.reseed_noise(config.seed ^ 0xA076_1D64_78BD_642F);
    let mut rng = SelfPlayRng::new(config.seed ^ 0xE703_7ED1_A0B4_28DB);
    let mut selfplay_stats = SelfPlayStats::default();

    let result = (|| {
        let mut ply = 0u16;
        loop {
            if let Some(outcome) = outcome_from_status(game, game.status(), adjudicator)? {
                buffer.assign_outcome(start_samples, outcome);
                return Ok(SelfPlayResult {
                    outcome: Some(outcome),
                    stop_reason: SelfPlayStopReason::Completed,
                    plies: ply,
                    samples_added: (buffer.sample_len() - start_samples) as u32,
                    policy_targets_added: (buffer.policy_len() - start_policies) as u32,
                    stats: selfplay_stats,
                });
            }
            if ply >= config.max_plies || game.history().remaining_capacity() == 0 {
                return Ok(SelfPlayResult {
                    outcome: None,
                    stop_reason: SelfPlayStopReason::MaxPlies,
                    plies: ply,
                    samples_added: (buffer.sample_len() - start_samples) as u32,
                    policy_targets_added: (buffer.policy_len() - start_policies) as u32,
                    stats: selfplay_stats,
                });
            }

            engine.reset_search_graph();
            let search = engine.search_batched(
                game,
                evaluator,
                adjudicator,
                config.simulations_per_move,
                batch_workspace,
            )?;
            if let Some(reason) = search.stop_reason {
                return Err(SelfPlayError::IncompleteSearch(reason));
            }
            accumulate_search_stats(&mut selfplay_stats, engine, &search);
            if let SearchDecision::Terminal(outcome) = search.decision {
                let side = game.position().side_to_move;
                let final_outcome = match outcome {
                    SearchOutcome::Draw => SelfPlayOutcome::Draw,
                    SearchOutcome::Win => SelfPlayOutcome::Win(side),
                    SearchOutcome::Loss => SelfPlayOutcome::Win(side.opposite()),
                };
                buffer.assign_outcome(start_samples, final_outcome);
                return Ok(SelfPlayResult {
                    outcome: Some(final_outcome),
                    stop_reason: SelfPlayStopReason::Completed,
                    plies: ply,
                    samples_added: (buffer.sample_len() - start_samples) as u32,
                    policy_targets_added: (buffer.policy_len() - start_policies) as u32,
                    stats: selfplay_stats,
                });
            }

            let sample_index = buffer.append_root(
                EvaluationState::from_game(game),
                engine,
                search.root,
                search.root_value,
            )?;
            let temperature = if ply < config.temperature_plies {
                config.temperature
            } else {
                0.0
            };
            match sample_root_action(engine, search.root, temperature, &mut rng)? {
                SearchDecision::Move(mv) => {
                    buffer.set_selected(sample_index, mv);
                    game.play(mv);
                    ply += 1;
                }
                SearchDecision::ClaimDraw | SearchDecision::ClaimDrawByMove(_) => {
                    buffer.assign_outcome(start_samples, SelfPlayOutcome::Draw);
                    return Ok(SelfPlayResult {
                        outcome: Some(SelfPlayOutcome::Draw),
                        stop_reason: SelfPlayStopReason::Completed,
                        plies: ply,
                        samples_added: (buffer.sample_len() - start_samples) as u32,
                        policy_targets_added: (buffer.policy_len() - start_policies) as u32,
                        stats: selfplay_stats,
                    });
                }
                SearchDecision::Terminal(outcome) => {
                    let side = game.position().side_to_move;
                    let final_outcome = match outcome {
                        SearchOutcome::Draw => SelfPlayOutcome::Draw,
                        SearchOutcome::Win => SelfPlayOutcome::Win(side),
                        SearchOutcome::Loss => SelfPlayOutcome::Win(side.opposite()),
                    };
                    buffer.assign_outcome(start_samples, final_outcome);
                    return Ok(SelfPlayResult {
                        outcome: Some(final_outcome),
                        stop_reason: SelfPlayStopReason::Completed,
                        plies: ply,
                        samples_added: (buffer.sample_len() - start_samples) as u32,
                        policy_targets_added: (buffer.policy_len() - start_policies) as u32,
                        stats: selfplay_stats,
                    });
                }
            }
        }
    })();

    engine.set_config(original_mcts_config);
    result
}
