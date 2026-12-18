use crate::game::{
    EndgameAdjudication, Game, GameResult, GameStatus, GameUndo, PositionKey, MAX_GAME_PLIES,
};
pub use crate::game::NETWORK_HISTORY;
use crate::tt::{
    EvalBucket, EvaluationCache, EvaluationPayload, InsertResult, PolicyArena, PolicyArenaError,
    TranspositionTable, TtBucket,
};
use crate::{generate_moves, Move, DEFAULT_MOVE_BUFFER_CAPACITY};

pub type NodeId = u32;
pub type EdgeId = u32;

pub const INVALID_NODE: NodeId = u32::MAX;
/// Sentinel stored in `MctsEdge::child` for virtual draw-claim actions.
pub const DRAW_CLAIM_NODE: NodeId = u32::MAX - 1;
pub const INVALID_EDGE: EdgeId = u32::MAX;

pub const NODE_EXPANDED: u16 = 1 << 0;
pub const NODE_TERMINAL: u16 = 1 << 1;
pub const NODE_EVALUATING: u16 = 1 << 2;

const TERMINAL_SHIFT: u16 = 3;
const TERMINAL_MASK: u16 = 0b11 << TERMINAL_SHIFT;
const TERMINAL_DRAW: u16 = 0b01 << TERMINAL_SHIFT;
const TERMINAL_WIN: u16 = 0b10 << TERMINAL_SHIFT;
const TERMINAL_LOSS: u16 = 0b11 << TERMINAL_SHIFT;

/// Search node header. Move-specific PUCT statistics live on edges because
/// AlphaZero selection is performed per action.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct MctsNode {
    pub first_edge: EdgeId,
    pub edge_count: u16,
    pub flags: u16,
    pub visits: u32,
    pub value_sum: f32,
}

impl MctsNode {
    pub const EMPTY: Self = Self {
        first_edge: INVALID_EDGE,
        edge_count: 0,
        flags: 0,
        visits: 0,
        value_sum: 0.0,
    };

    #[inline(always)]
    pub const fn is_expanded(self) -> bool {
        (self.flags & NODE_EXPANDED) != 0
    }

    #[inline(always)]
    pub const fn is_terminal(self) -> bool {
        (self.flags & NODE_TERMINAL) != 0
    }

    #[inline(always)]
    pub fn mean_value(self) -> f32 {
        if self.visits == 0 {
            0.0
        } else {
            self.value_sum / self.visits as f32
        }
    }

    #[inline(always)]
    pub const fn terminal_outcome(self) -> Option<SearchOutcome> {
        if (self.flags & NODE_TERMINAL) == 0 {
            return None;
        }
        match self.flags & TERMINAL_MASK {
            TERMINAL_DRAW => Some(SearchOutcome::Draw),
            TERMINAL_WIN => Some(SearchOutcome::Win),
            TERMINAL_LOSS => Some(SearchOutcome::Loss),
            _ => None,
        }
    }
}

/// One action from a node. Complete move identity is the packed u64. A virtual
/// draw claim is identified by `child == DRAW_CLAIM_NODE`: `Move::EMPTY` means
/// claim the already-repeated current position, while a non-empty move means
/// claim before executing that declared move. `Move::EMPTY` is never generated
/// as a legal board move.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct MctsEdge {
    pub mv: Move,
    pub child: NodeId,
    pub visits: u32,
    pub value_sum: f32,
    pub prior: f32,
}

impl MctsEdge {
    pub const EMPTY: Self = Self {
        mv: Move::EMPTY,
        child: INVALID_NODE,
        visits: 0,
        value_sum: 0.0,
        prior: 0.0,
    };

    #[inline(always)]
    pub fn mean_value(self) -> f32 {
        if self.visits == 0 {
            0.0
        } else {
            self.value_sum / self.visits as f32
        }
    }

    #[inline(always)]
    pub const fn is_draw_claim(self) -> bool {
        self.child == DRAW_CLAIM_NODE
    }

    #[inline(always)]
    pub const fn is_current_position_draw_claim(self) -> bool {
        self.is_draw_claim() && self.mv.raw() == Move::EMPTY.raw()
    }

    #[inline(always)]
    pub const fn is_pre_move_draw_claim(self) -> bool {
        self.is_draw_claim() && self.mv.raw() != Move::EMPTY.raw()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeRange {
    pub first: EdgeId,
    pub count: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaError {
    NodeCapacityExceeded,
    EdgeCapacityExceeded,
    TooManyEdgesForNode,
}

/// Caller-backed fixed arenas for MCTS. No Vec, map, linked allocation, Box or
/// per-node allocation exists in the core. Nodes and edges are stable indices.
pub struct MctsArena<'a> {
    nodes: &'a mut [MctsNode],
    edges: &'a mut [MctsEdge],
    next_node: usize,
    next_edge: usize,
}

impl<'a> MctsArena<'a> {
    pub fn new(nodes: &'a mut [MctsNode], edges: &'a mut [MctsEdge]) -> Self {
        Self {
            nodes,
            edges,
            next_node: 0,
            next_edge: 0,
        }
    }

    #[inline(always)]
    pub const fn node_len(&self) -> usize {
        self.next_node
    }

    #[inline(always)]
    pub const fn edge_len(&self) -> usize {
        self.next_edge
    }

    #[inline(always)]
    pub fn node(&self, id: NodeId) -> &MctsNode {
        &self.nodes[id as usize]
    }

    #[inline(always)]
    pub fn node_mut(&mut self, id: NodeId) -> &mut MctsNode {
        &mut self.nodes[id as usize]
    }

    #[inline(always)]
    pub fn edge(&self, id: EdgeId) -> &MctsEdge {
        &self.edges[id as usize]
    }

    #[inline(always)]
    pub fn edge_mut(&mut self, id: EdgeId) -> &mut MctsEdge {
        &mut self.edges[id as usize]
    }

    pub fn clear(&mut self) {
        self.next_node = 0;
        self.next_edge = 0;
    }

    #[inline]
    pub fn alloc_node(&mut self) -> Result<NodeId, ArenaError> {
        if self.next_node >= self.nodes.len() || self.next_node >= DRAW_CLAIM_NODE as usize {
            return Err(ArenaError::NodeCapacityExceeded);
        }
        let id = self.next_node as NodeId;
        self.nodes[self.next_node] = MctsNode::EMPTY;
        self.next_node += 1;
        Ok(id)
    }

    /// Reserve one contiguous action range for a node. Contiguity is critical
    /// for cache-friendly PUCT scans. Public allocation clears the range so the
    /// arena remains safe to inspect directly in tests/tools.
    #[inline]
    pub fn alloc_edges(&mut self, count: usize) -> Result<EdgeRange, ArenaError> {
        let range = self.reserve_edges(count)?;
        let start = range.first as usize;
        let end = start + range.count as usize;
        let mut i = start;
        while i < end {
            self.edges[i] = MctsEdge::EMPTY;
            i += 1;
        }
        Ok(range)
    }

    /// Search-only reservation. `expand_node` overwrites every field of every
    /// reserved edge before publishing the range on the node, avoiding a second
    /// full initialization pass in the hot expansion path.
    #[inline]
    fn reserve_edges(&mut self, count: usize) -> Result<EdgeRange, ArenaError> {
        if count > u16::MAX as usize {
            return Err(ArenaError::TooManyEdgesForNode);
        }
        if self.next_edge + count > self.edges.len() || self.next_edge > u32::MAX as usize {
            return Err(ArenaError::EdgeCapacityExceeded);
        }
        let first = self.next_edge as EdgeId;
        self.next_edge += count;
        Ok(EdgeRange {
            first,
            count: count as u16,
        })
    }

    #[inline(always)]
    pub fn set_expanded(&mut self, node: NodeId, range: EdgeRange) {
        let n = self.node_mut(node);
        n.first_edge = range.first;
        n.edge_count = range.count;
        n.flags |= NODE_EXPANDED;
    }

    #[inline(always)]
    fn set_terminal(&mut self, node: NodeId, outcome: SearchOutcome) {
        let code = match outcome {
            SearchOutcome::Win => TERMINAL_WIN,
            SearchOutcome::Draw => TERMINAL_DRAW,
            SearchOutcome::Loss => TERMINAL_LOSS,
        };
        let n = self.node_mut(node);
        n.flags = (n.flags & !TERMINAL_MASK) | NODE_TERMINAL | code;
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wdl {
    pub win: f32,
    pub draw: f32,
    pub loss: f32,
}

impl Wdl {
    pub const DRAW: Self = Self {
        win: 0.0,
        draw: 1.0,
        loss: 0.0,
    };

    #[inline(always)]
    pub const fn value(self) -> f32 {
        self.win - self.loss
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluationError {
    Unavailable,
    InvalidOutput,
}

/// Semantic identity of a cached component. `family` distinguishes evaluator /
/// adjudicator implementations; `version` must change whenever weights or
/// adjudication logic change. MCTS invalidates the complete coupled search
/// state when either epoch changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheEpoch {
    pub family: u64,
    pub version: u64,
    pub weights_crc32: u32,
}

impl CacheEpoch {
    pub const fn new(family: u64, version: u64) -> Self {
        Self { family, version, weights_crc32: 0 }
    }

    pub const fn for_weights(family: u64, version: u64, weights_crc32: u32) -> Self {
        Self { family, version, weights_crc32 }
    }
}

/// Fixed neural-network input descriptor. The backend is free to turn these
/// fields into planes/scalars, but it never needs to clone the full GameHistory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct EvaluationState {
    /// history[0] is current, then parent, grandparent, ...
    pub history: [PositionKey; NETWORK_HISTORY],
    pub history_len: u8,
    pub current_repetitions: u8,
    pub reversible_len: u16,
    pub material_unchanged_plies: u8,
    pub king_only_plies: u8,
    pub three_vs_one_moves: u8,
    pub big_road_chase_moves: u8,
    /// 0=None, 1=White, 2=Black. Primitive codes keep this structure stable
    /// for file/FFI/GPU staging instead of relying on Option enum layout.
    pub three_vs_one_side: u8,
    pub big_road_chaser: u8,
    pub _reserved: [u8; 2],
}

impl EvaluationState {
    pub const EMPTY: Self = Self {
        history: [PositionKey(0); NETWORK_HISTORY],
        history_len: 0,
        current_repetitions: 0,
        reversible_len: 0,
        material_unchanged_plies: 0,
        king_only_plies: 0,
        three_vs_one_moves: 0,
        big_road_chase_moves: 0,
        three_vs_one_side: 0,
        big_road_chaser: 0,
        _reserved: [0; 2],
    };

    pub fn from_game(game: &Game) -> Self {
        let mut history = [PositionKey::default(); NETWORK_HISTORY];
        let mut history_len = 0usize;
        while history_len < NETWORK_HISTORY {
            match game.history().key_from_end(history_len) {
                Some(key) => history[history_len] = key,
                None => break,
            }
            history_len += 1;
        }
        let counters = game.counters();
        let side_code = |side: Option<crate::Side>| match side {
            None => 0u8,
            Some(crate::Side::White) => 1u8,
            Some(crate::Side::Black) => 2u8,
        };
        Self {
            history,
            history_len: history_len as u8,
            current_repetitions: game.history().occurrences_of_current(),
            reversible_len: game.history().reversible_len().min(u16::MAX as usize) as u16,
            material_unchanged_plies: counters.material_unchanged_plies,
            king_only_plies: counters.king_only_plies,
            three_vs_one_moves: counters.three_vs_one_moves,
            big_road_chase_moves: counters.big_road_chase_moves,
            three_vs_one_side: side_code(counters.three_vs_one_side),
            big_road_chaser: side_code(counters.big_road_chaser),
            _reserved: [0; 2],
        }
    }

    #[inline(always)]
    pub const fn position(self) -> crate::Position {
        self.history[0].to_position()
    }
}

/// One item in a future/accelerated NN batch. Moves for this item occupy
/// `moves[move_offset .. move_offset + move_count]`; output priors use exactly
/// the same flat range. This representation contains no Vec/slice pointer per
/// request and can be copied to FFI/GPU staging buffers efficiently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BatchEvaluationRequest {
    pub state: EvaluationState,
    pub move_offset: u32,
    pub move_count: u16,
    pub _reserved: u16,
}

impl BatchEvaluationRequest {
    pub const EMPTY: Self = Self {
        state: EvaluationState::EMPTY,
        move_offset: 0,
        move_count: 0,
        _reserved: 0,
    };
}

/// Batched neural boundary. MCTS v0.7 can already consume a batch backend via
/// `BatchAsEvaluator`; the request layout is intentionally ready for a later
/// multi-leaf/multi-game scheduler without changing model-facing APIs.
pub trait BatchEvaluator {
    fn cache_epoch(&self) -> CacheEpoch;

    fn evaluate_batch(
        &mut self,
        requests: &[BatchEvaluationRequest],
        legal_moves: &[Move],
        priors: &mut [f32],
        wdls: &mut [Wdl],
    ) -> Result<(), EvaluationError>;
}

/// Deterministic batched evaluator for tests and transport validation.
/// Every legal move receives the same prior and every state evaluates to draw.
pub struct UniformBatchEvaluator;

impl BatchEvaluator for UniformBatchEvaluator {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x554E_4946_4241_5443, 0)
    }

    fn evaluate_batch(
        &mut self,
        requests: &[BatchEvaluationRequest],
        _legal_moves: &[Move],
        priors: &mut [f32],
        wdls: &mut [Wdl],
    ) -> Result<(), EvaluationError> {
        if requests.len() != wdls.len() {
            return Err(EvaluationError::InvalidOutput);
        }
        let mut r = 0usize;
        while r < requests.len() {
            let req = requests[r];
            let start = req.move_offset as usize;
            let count = req.move_count as usize;
            let end = start.checked_add(count).ok_or(EvaluationError::InvalidOutput)?;
            if count == 0 || end > priors.len() {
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

/// Zero-allocation adapter that lets the current synchronous MCTS call a batch
/// backend with a batch of one. A later multi-leaf/multi-game scheduler can
/// aggregate these same requests without changing the network contract again.
pub struct BatchAsEvaluator<'a, B: BatchEvaluator> {
    backend: &'a mut B,
}

impl<'a, B: BatchEvaluator> BatchAsEvaluator<'a, B> {
    pub fn new(backend: &'a mut B) -> Self {
        Self { backend }
    }
}

impl<B: BatchEvaluator> Evaluator for BatchAsEvaluator<'_, B> {
    fn cache_epoch(&self) -> CacheEpoch {
        self.backend.cache_epoch()
    }

    fn evaluate(
        &mut self,
        game: &Game,
        legal_moves: &[Move],
        priors: &mut [f32],
    ) -> Result<Wdl, EvaluationError> {
        if legal_moves.is_empty() || legal_moves.len() != priors.len() || legal_moves.len() > u16::MAX as usize {
            return Err(EvaluationError::InvalidOutput);
        }
        let request = BatchEvaluationRequest {
            state: EvaluationState::from_game(game),
            move_offset: 0,
            move_count: legal_moves.len() as u16,
            _reserved: 0,
        };
        let mut wdls = [Wdl::DRAW; 1];
        self.backend.evaluate_batch(
            core::slice::from_ref(&request),
            legal_moves,
            priors,
            &mut wdls,
        )?;
        Ok(wdls[0])
    }
}

/// Neural/evaluation boundary. The evaluator receives the exact generated legal
/// full moves and returns one prior per move. This intentionally avoids assuming
/// that `from * 32 + to` uniquely identifies Russian multi-captures.
pub trait Evaluator {
    fn cache_epoch(&self) -> CacheEpoch;

    fn evaluate(
        &mut self,
        game: &Game,
        legal_moves: &[Move],
        priors: &mut [f32],
    ) -> Result<Wdl, EvaluationError>;
}

/// Deterministic evaluator useful for tests and for validating MCTS itself before
/// a neural backend exists. It is not intended to be a playing-strength model.
pub struct UniformEvaluator;

impl Evaluator for UniformEvaluator {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x554E_4946_4F52_4D45, 0)
    }

    fn evaluate(
        &mut self,
        _game: &Game,
        legal_moves: &[Move],
        priors: &mut [f32],
    ) -> Result<Wdl, EvaluationError> {
        if priors.len() != legal_moves.len() || legal_moves.is_empty() {
            return Err(EvaluationError::InvalidOutput);
        }
        let p = 1.0 / legal_moves.len() as f32;
        let mut i = 0usize;
        while i < priors.len() {
            priors[i] = p;
            i += 1;
        }
        Ok(Wdl::DRAW)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchOutcome {
    Win,
    Draw,
    Loss,
}

impl SearchOutcome {
    #[inline(always)]
    pub const fn value(self) -> f32 {
        match self {
            Self::Win => 1.0,
            Self::Draw => 0.0,
            Self::Loss => -1.0,
        }
    }
}

/// Optional heuristic for unresolved interior leaves only. Never labels a game.
#[derive(Default)]
pub struct NeuralLeafCutoff {
    pub cutoffs: u64,
}

impl Adjudicator for NeuralLeafCutoff {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x4e4e_4355_544f_4646, 1)
    }

    fn adjudicate(&mut self, _: &Game, _: EndgameAdjudication) -> Option<SearchOutcome> {
        None
    }

    fn use_neural_leaf(&mut self, reason: EndgameAdjudication) -> bool {
        if reason != EndgameAdjudication::LoneKingOnBigRoadFiveMoveRule {
            return false;
        }
        self.cutoffs += 1;
        true
    }
}

pub trait Adjudicator {
    /// Opt in only for unresolved non-root leaves. Include policy in cache_epoch.
    fn use_neural_leaf(&mut self, _reason: EndgameAdjudication) -> bool { false }

    fn cache_epoch(&self) -> CacheEpoch;

    fn adjudicate(
        &mut self,
        game: &Game,
        reason: EndgameAdjudication,
    ) -> Option<SearchOutcome>;
}

pub struct NoAdjudicator;

impl Adjudicator for NoAdjudicator {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x4E4F_5F41_444A_5544, 0)
    }

    fn adjudicate(
        &mut self,
        _game: &Game,
        _reason: EndgameAdjudication,
    ) -> Option<SearchOutcome> {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MctsConfig {
    pub cpuct: f32,
    pub max_depth: u16,
    /// AlphaZero root exploration noise. Set fraction to 0 for deterministic
    /// analysis/search; self-play normally uses a positive fraction.
    pub root_dirichlet_alpha: f32,
    pub root_noise_fraction: f32,
}

impl Default for MctsConfig {
    fn default() -> Self {
        Self {
            cpuct: 1.5,
            max_depth: 256,
            root_dirichlet_alpha: 0.3,
            root_noise_fraction: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchDecision {
    Move(Move),
    /// Claim because the current position has already occurred three times.
    ClaimDraw,
    /// Claim before executing the declared move that would create the third
    /// occurrence, as explicitly allowed by the rules.
    ClaimDrawByMove(Move),
    Terminal(SearchOutcome),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchStats {
    pub simulations: u32,
    pub expansions: u32,
    pub tt_hits: u32,
    pub tt_misses: u32,
    pub eval_cache_hits: u32,
    pub eval_cache_misses: u32,
    pub cycle_draws: u32,
    pub depth_cutoffs: u32,
    pub history_cutoffs: u32,
    pub resource_stops: u32,
    /// Number of actual backend calls made by true batched MCTS.
    pub nn_batches: u32,
    /// Number of leaf states sent to the backend across those calls.
    pub nn_evaluations: u32,
    /// Collection attempts that encountered a leaf already pending in the same batch.
    pub batch_stalls: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchStopReason {
    NodeCapacity,
    EdgeCapacity,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchResult {
    pub root: NodeId,
    pub decision: SearchDecision,
    pub root_value: f32,
    pub stats: SearchStats,
    /// Search may return useful accumulated statistics when a fixed arena fills.
    pub stop_reason: Option<SearchStopReason>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchError {
    Arena(ArenaError),
    Evaluation(EvaluationError),
    AdjudicationRequired(EndgameAdjudication),
    PolicyArenaTooSmall,
    BatchWorkspaceTooSmall,
    NoRootAction,
}

impl From<ArenaError> for SearchError {
    fn from(value: ArenaError) -> Self {
        Self::Arena(value)
    }
}

impl From<EvaluationError> for SearchError {
    fn from(value: EvaluationError) -> Self {
        Self::Evaluation(value)
    }
}

pub const MAX_SEARCH_DEPTH: usize = MAX_GAME_PLIES;

/// Fixed search scratch. One instance is reused for every simulation. The large
/// `GameHistory` is never cloned; only compact `GameUndo` records are stacked.
pub struct MctsScratch {
    moves: [Move; DEFAULT_MOVE_BUFFER_CAPACITY],
    priors: [f32; DEFAULT_MOVE_BUFFER_CAPACITY],
    path_nodes: [NodeId; MAX_SEARCH_DEPTH + 1],
    path_edges: [EdgeId; MAX_SEARCH_DEPTH],
    undos: [GameUndo; MAX_SEARCH_DEPTH],
    /// Ephemeral Dirichlet vector for the current root only. It never mutates
    /// cached/stored edge priors, so a transposed node remains model-pure.
    root_noise: [f32; DEFAULT_MOVE_BUFFER_CAPACITY],
    root_noise_len: u16,
}

impl MctsScratch {
    pub const fn new() -> Self {
        Self {
            moves: [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY],
            priors: [0.0; DEFAULT_MOVE_BUFFER_CAPACITY],
            path_nodes: [INVALID_NODE; MAX_SEARCH_DEPTH + 1],
            path_edges: [INVALID_EDGE; MAX_SEARCH_DEPTH],
            undos: [GameUndo::EMPTY; MAX_SEARCH_DEPTH],
            root_noise: [0.0; DEFAULT_MOVE_BUFFER_CAPACITY],
            root_noise_len: 0,
        }
    }
}

impl Default for MctsScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchWorkspaceError {
    ZeroBatchCapacity,
    RequestCapacityMismatch,
    MoveCapacityTooSmall,
    PathCapacityTooSmall,
}

/// One deferred neural evaluation collected by batched MCTS.
/// Paths and legal moves live in caller-owned flat arrays inside
/// `BatchSearchWorkspace`, so this record remains compact and trivially copyable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PendingEvaluation {
    pub node: NodeId,
    pub search_hash: u64,
    pub key: crate::game::SearchKey,
    pub move_offset: u32,
    pub move_count: u16,
    pub depth: u16,
    pub pre_move_claims: [u64; 4],
    pub current_claimable: u8,
    pub expand_node: u8,
    pub _reserved: [u8; 6],
}

impl PendingEvaluation {
    pub const EMPTY: Self = Self {
        node: INVALID_NODE,
        search_hash: 0,
        key: crate::game::SearchKey::EMPTY,
        move_offset: 0,
        move_count: 0,
        depth: 0,
        pre_move_claims: [0; 4],
        current_claimable: 0,
        expand_node: 0,
        _reserved: [0; 6],
    };

    #[inline(always)]
    pub const fn has_any_claim(self) -> bool {
        self.current_claimable != 0
            || self.pre_move_claims[0] != 0
            || self.pre_move_claims[1] != 0
            || self.pre_move_claims[2] != 0
            || self.pre_move_claims[3] != 0
    }
}

/// Caller-backed scratch for true multi-leaf neural batching.
///
/// The workspace owns no memory. For a batch capacity `B`, the caller supplies:
/// - B requests / WDL outputs / pending descriptors;
/// - B * 256 move/prior slots;
/// - B * (MAX_SEARCH_DEPTH + 1) path-node slots;
/// - B * MAX_SEARCH_DEPTH path-edge slots.
///
/// This lets MCTS gather independent pending leaves, call the NN once, then
/// finish expansion/backup for the whole batch without cloning `GameHistory`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchCollectResult {
    Completed,
    Pending,
    Blocked,
}

pub struct BatchSearchWorkspace<'a> {
    requests: &'a mut [BatchEvaluationRequest],
    wdls: &'a mut [Wdl],
    pending: &'a mut [PendingEvaluation],
    moves: &'a mut [Move],
    priors: &'a mut [f32],
    path_nodes: &'a mut [NodeId],
    path_edges: &'a mut [EdgeId],
    batch_capacity: usize,
    move_cursor: usize,
}

impl<'a> BatchSearchWorkspace<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        requests: &'a mut [BatchEvaluationRequest],
        wdls: &'a mut [Wdl],
        pending: &'a mut [PendingEvaluation],
        moves: &'a mut [Move],
        priors: &'a mut [f32],
        path_nodes: &'a mut [NodeId],
        path_edges: &'a mut [EdgeId],
    ) -> Result<Self, BatchWorkspaceError> {
        let batch_capacity = requests.len();
        if batch_capacity == 0 {
            return Err(BatchWorkspaceError::ZeroBatchCapacity);
        }
        if wdls.len() < batch_capacity || pending.len() < batch_capacity {
            return Err(BatchWorkspaceError::RequestCapacityMismatch);
        }
        let move_need = batch_capacity
            .checked_mul(DEFAULT_MOVE_BUFFER_CAPACITY)
            .ok_or(BatchWorkspaceError::MoveCapacityTooSmall)?;
        if move_need > u32::MAX as usize || moves.len() < move_need || priors.len() < move_need {
            return Err(BatchWorkspaceError::MoveCapacityTooSmall);
        }
        let node_need = batch_capacity
            .checked_mul(MAX_SEARCH_DEPTH + 1)
            .ok_or(BatchWorkspaceError::PathCapacityTooSmall)?;
        let edge_need = batch_capacity
            .checked_mul(MAX_SEARCH_DEPTH)
            .ok_or(BatchWorkspaceError::PathCapacityTooSmall)?;
        if path_nodes.len() < node_need || path_edges.len() < edge_need {
            return Err(BatchWorkspaceError::PathCapacityTooSmall);
        }
        Ok(Self {
            requests,
            wdls,
            pending,
            moves,
            priors,
            path_nodes,
            path_edges,
            batch_capacity,
            move_cursor: 0,
        })
    }

    #[inline(always)]
    pub const fn batch_capacity(&self) -> usize {
        self.batch_capacity
    }

    #[inline]
    fn begin_batch(&mut self) {
        self.move_cursor = 0;
    }

    #[inline]
    fn reserve_moves(&mut self, count: usize) -> Result<usize, SearchError> {
        let end = self
            .move_cursor
            .checked_add(count)
            .ok_or(SearchError::BatchWorkspaceTooSmall)?;
        if end > self.moves.len() || end > self.priors.len() {
            return Err(SearchError::BatchWorkspaceTooSmall);
        }
        let start = self.move_cursor;
        self.move_cursor = end;
        Ok(start)
    }

    #[inline(always)]
    fn path_node_base(&self, slot: usize) -> usize {
        slot * (MAX_SEARCH_DEPTH + 1)
    }

    #[inline(always)]
    fn path_edge_base(&self, slot: usize) -> usize {
        slot * MAX_SEARCH_DEPTH
    }
}

/// Lifetime storage diagnostics; counters include all attempted games, even
/// aborted searches. Peaks are per engine/worker, not summed across workers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MctsStorageStats {
    pub tt_replacements: u64,
    pub eval_replacements: u64,
    pub policy_resets: u64,
    pub peak_nodes: usize,
    pub peak_edges: usize,
    pub peak_policy_values: usize,
}

impl MctsStorageStats {
    pub fn merge(&mut self, other: Self) {
        self.tt_replacements = self.tt_replacements.saturating_add(other.tt_replacements);
        self.eval_replacements = self.eval_replacements.saturating_add(other.eval_replacements);
        self.policy_resets = self.policy_resets.saturating_add(other.policy_resets);
        self.peak_nodes = self.peak_nodes.max(other.peak_nodes);
        self.peak_edges = self.peak_edges.max(other.peak_edges);
        self.peak_policy_values = self.peak_policy_values.max(other.peak_policy_values);
    }
}

/// Complete caller-backed MCTS workspace. All large storage is supplied by the
/// caller as fixed arrays/slices; the engine performs no dynamic allocation.
pub struct MctsEngine<'a> {
    arena: MctsArena<'a>,
    tt: TranspositionTable<'a>,
    eval_cache: EvaluationCache<'a>,
    policy_arena: PolicyArena<'a>,
    scratch: &'a mut MctsScratch,
    config: MctsConfig,
    evaluator_epoch: Option<CacheEpoch>,
    adjudicator_epoch: Option<CacheEpoch>,
    rng_state: u64,
    storage_stats: MctsStorageStats,
}

impl<'a> MctsEngine<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nodes: &'a mut [MctsNode],
        edges: &'a mut [MctsEdge],
        tt_buckets: &'a mut [TtBucket],
        eval_buckets: &'a mut [EvalBucket],
        policy_values: &'a mut [f32],
        scratch: &'a mut MctsScratch,
        config: MctsConfig,
    ) -> Self {
        let mut engine = Self {
            arena: MctsArena::new(nodes, edges),
            tt: TranspositionTable::new(tt_buckets),
            eval_cache: EvaluationCache::new(eval_buckets),
            policy_arena: PolicyArena::new(policy_values),
            scratch,
            config,
            evaluator_epoch: None,
            adjudicator_epoch: None,
            rng_state: 0xA5A5_0123_DA7A_64E1,
            storage_stats: MctsStorageStats::default(),
        };
        // Caller-owned arrays may contain data from an older engine instance.
        // Cursors alone are not enough: stale TT NodeIds / policy handles would
        // otherwise become valid-looking references into the new arenas.
        engine.reset();
        engine
    }

    /// Includes the current graph and historical peaks before any clear.
    pub fn storage_stats(&self) -> MctsStorageStats {
        let mut stats = self.storage_stats;
        stats.peak_nodes = stats.peak_nodes.max(self.arena.node_len());
        stats.peak_edges = stats.peak_edges.max(self.arena.edge_len());
        stats.peak_policy_values = stats.peak_policy_values.max(self.policy_arena.len());
        stats
    }

    fn record_storage_peaks(&mut self) {
        self.storage_stats = self.storage_stats();
    }

    /// Clear all coupled arenas/tables together so no TT or policy handle can
    /// outlive the storage it references.
    pub fn reset(&mut self) {
        self.record_storage_peaks();
        self.arena.clear();
        self.tt.clear();
        self.eval_cache.clear();
        self.policy_arena.clear();
        self.scratch.root_noise_len = 0;
        self.evaluator_epoch = None;
        self.adjudicator_epoch = None;
    }

    /// Clear the graph/visit statistics while preserving NN evaluation cache and
    /// policy arena. Self-play uses this between played moves so every target is
    /// based on a fresh simulation budget while expensive model evaluations can
    /// still be reused safely for the same model epoch.
    pub fn reset_search_graph(&mut self) {
        self.record_storage_peaks();
        self.arena.clear();
        // NodeIds are arena-local and immediately reusable after clear().
        // Bump the TT validity epoch instead of memset-clearing every bucket;
        // probes reject all entries from older graph generations.
        self.tt.next_generation();
        self.scratch.root_noise_len = 0;
    }

    /// Deterministic seed for root Dirichlet noise. A self-play worker should use
    /// a distinct seed per game/worker. Zero is accepted and remapped internally.
    pub fn reseed_noise(&mut self, seed: u64) {
        self.rng_state = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
    }

    #[inline(always)]
    fn next_random_u64(&mut self) -> u64 {
        // xorshift64*: tiny state, deterministic, and sufficient for search
        // exploration noise / temperature sampling seeds (not cryptography).
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline(always)]
    fn random_open01(&mut self) -> f64 {
        open_unit(self.next_random_u64())
    }

    fn random_standard_normal(&mut self) -> f64 {
        let u1 = self.random_open01();
        let u2 = self.random_open01();
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }

    fn random_gamma(&mut self, alpha: f64) -> f64 {
        // Marsaglia-Tsang. For alpha < 1 use the standard boost identity.
        if alpha < 1.0 {
            let u = self.random_open01();
            return self.random_gamma(alpha + 1.0) * u.powf(1.0 / alpha);
        }
        let d = alpha - 1.0 / 3.0;
        let c = (1.0 / (9.0 * d)).sqrt();
        loop {
            let x = self.random_standard_normal();
            let one = 1.0 + c * x;
            if one <= 0.0 {
                continue;
            }
            let v = one * one * one;
            let u = self.random_open01();
            if u < 1.0 - 0.0331 * x * x * x * x
                || u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln())
            {
                return d * v;
            }
        }
    }

    fn prepare_root_noise(&mut self, root: NodeId) -> Result<(), SearchError> {
        self.scratch.root_noise_len = 0;
        if self.config.root_noise_fraction == 0.0 {
            return Ok(());
        }
        let node = *self.arena.node(root);
        if !node.is_expanded() || node.edge_count == 0 {
            return Ok(());
        }

        // Normal board moves are emitted before virtual draw-claim edges.
        let mut normal = 0usize;
        while normal < node.edge_count as usize {
            if self.arena.edge(node.first_edge + normal as u32).is_draw_claim() {
                break;
            }
            normal += 1;
        }
        if normal == 0 || normal > DEFAULT_MOVE_BUFFER_CAPACITY {
            return Ok(());
        }

        let alpha = self.config.root_dirichlet_alpha as f64;
        let mut sum = 0.0f64;
        let mut i = 0usize;
        while i < normal {
            let x = self.random_gamma(alpha);
            self.scratch.root_noise[i] = x as f32;
            sum += x;
            i += 1;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(SearchError::Evaluation(EvaluationError::InvalidOutput));
        }
        let inv = 1.0 / sum;
        i = 0;
        while i < normal {
            self.scratch.root_noise[i] = (self.scratch.root_noise[i] as f64 * inv) as f32;
            i += 1;
        }
        self.scratch.root_noise_len = normal as u16;
        Ok(())
    }

    fn prepare_cache_epoch_values(
        &mut self,
        evaluator_epoch: CacheEpoch,
        adjudicator_epoch: CacheEpoch,
    ) {
        if self.evaluator_epoch != Some(evaluator_epoch)
            || self.adjudicator_epoch != Some(adjudicator_epoch)
        {
            self.reset();
            self.evaluator_epoch = Some(evaluator_epoch);
            self.adjudicator_epoch = Some(adjudicator_epoch);
        }
    }

    fn prepare_cache_epochs<E: Evaluator, A: Adjudicator>(
        &mut self,
        evaluator: &E,
        adjudicator: &A,
    ) {
        self.prepare_cache_epoch_values(evaluator.cache_epoch(), adjudicator.cache_epoch());
    }

    fn prepare_batch_cache_epochs<B: BatchEvaluator, A: Adjudicator>(
        &mut self,
        evaluator: &B,
        adjudicator: &A,
    ) {
        self.prepare_cache_epoch_values(evaluator.cache_epoch(), adjudicator.cache_epoch());
    }

    #[inline(always)]
    pub const fn config(&self) -> MctsConfig {
        self.config
    }

    #[inline(always)]
    pub fn set_config(&mut self, config: MctsConfig) {
        self.config = config;
    }

    #[inline(always)]
    pub const fn node_len(&self) -> usize {
        self.arena.node_len()
    }

    #[inline(always)]
    pub const fn edge_len(&self) -> usize {
        self.arena.edge_len()
    }

    #[inline(always)]
    pub fn node(&self, id: NodeId) -> &MctsNode {
        self.arena.node(id)
    }

    #[inline(always)]
    pub fn edge(&self, id: EdgeId) -> &MctsEdge {
        self.arena.edge(id)
    }

    #[inline]
    pub fn root_edge(&self, root: NodeId, index: usize) -> Option<&MctsEdge> {
        let node = *self.arena.node(root);
        if index >= node.edge_count as usize {
            return None;
        }
        Some(self.arena.edge(node.first_edge + index as u32))
    }

    pub fn search<E: Evaluator, A: Adjudicator>(
        &mut self,
        game: &mut Game,
        evaluator: &mut E,
        adjudicator: &mut A,
        simulations: u32,
    ) -> Result<SearchResult, SearchError> {
        if simulations == 0 {
            return Err(SearchError::NoRootAction);
        }
        if !self.config.cpuct.is_finite() || self.config.cpuct < 0.0 {
            return Err(SearchError::Evaluation(EvaluationError::InvalidOutput));
        }
        if !self.config.root_noise_fraction.is_finite()
            || self.config.root_noise_fraction < 0.0
            || self.config.root_noise_fraction > 1.0
            || (self.config.root_noise_fraction > 0.0
                && (!self.config.root_dirichlet_alpha.is_finite()
                    || self.config.root_dirichlet_alpha <= 0.0))
        {
            return Err(SearchError::Evaluation(EvaluationError::InvalidOutput));
        }
        self.scratch.root_noise_len = 0;

        // Expanded-node priors, visit statistics, terminal adjudications and
        // eval-cache payloads are all model/adjudicator dependent. Any semantic
        // epoch change invalidates the entire coupled search graph.
        self.prepare_cache_epochs(evaluator, adjudicator);
        self.eval_cache.next_generation();

        let mut stats = SearchStats::default();
        let root = self.get_or_create_node(game, 1023, &mut stats)?;
        let mut stop_reason = None;
        if self.config.root_noise_fraction > 0.0 && self.arena.node(root).is_expanded() {
            self.prepare_root_noise(root)?;
        }

        let mut i = 0u32;
        while i < simulations {
            match self.simulate(game, root, evaluator, adjudicator, &mut stats) {
                Ok(()) => {
                    stats.simulations = stats.simulations.saturating_add(1);
                    i += 1;
                    if self.config.root_noise_fraction > 0.0
                        && self.scratch.root_noise_len == 0
                        && self.arena.node(root).is_expanded()
                    {
                        self.prepare_root_noise(root)?;
                    }
                }
                Err(SearchError::Arena(ArenaError::NodeCapacityExceeded)) => {
                    if stats.simulations == 0 {
                        return Err(SearchError::Arena(ArenaError::NodeCapacityExceeded));
                    }
                    stats.resource_stops = stats.resource_stops.saturating_add(1);
                    stop_reason = Some(SearchStopReason::NodeCapacity);
                    break;
                }
                Err(SearchError::Arena(ArenaError::EdgeCapacityExceeded)) => {
                    if stats.simulations == 0 {
                        return Err(SearchError::Arena(ArenaError::EdgeCapacityExceeded));
                    }
                    stats.resource_stops = stats.resource_stops.saturating_add(1);
                    stop_reason = Some(SearchStopReason::EdgeCapacity);
                    break;
                }
                Err(e) => return Err(e),
            }
        }

        let node = *self.arena.node(root);
        let root_value = node.mean_value();
        let decision = if let Some(outcome) = node.terminal_outcome() {
            SearchDecision::Terminal(outcome)
        } else {
            self.best_root_action(root)?
        };

        Ok(SearchResult {
            root,
            decision,
            root_value,
            stats,
            stop_reason,
        })
    }


    /// True multi-leaf PUCT search. Several independent leaf evaluations are
    /// collected from the same tree, emitted in one `BatchEvaluator` call, then
    /// expanded/backed up together. Pending paths receive one temporary virtual
    /// visit so subsequent collection attempts prefer different leaves without
    /// permanently biasing statistics.
    pub fn search_batched<B: BatchEvaluator, A: Adjudicator>(
        &mut self,
        game: &mut Game,
        evaluator: &mut B,
        adjudicator: &mut A,
        simulations: u32,
        workspace: &mut BatchSearchWorkspace<'_>,
    ) -> Result<SearchResult, SearchError> {
        if simulations == 0 {
            return Err(SearchError::NoRootAction);
        }
        if !self.config.cpuct.is_finite() || self.config.cpuct < 0.0 {
            return Err(SearchError::Evaluation(EvaluationError::InvalidOutput));
        }
        if !self.config.root_noise_fraction.is_finite()
            || self.config.root_noise_fraction < 0.0
            || self.config.root_noise_fraction > 1.0
            || (self.config.root_noise_fraction > 0.0
                && (!self.config.root_dirichlet_alpha.is_finite()
                    || self.config.root_dirichlet_alpha <= 0.0))
        {
            return Err(SearchError::Evaluation(EvaluationError::InvalidOutput));
        }

        self.scratch.root_noise_len = 0;
        self.prepare_batch_cache_epochs(evaluator, adjudicator);
        self.eval_cache.next_generation();

        let mut stats = SearchStats::default();
        let root = self.get_or_create_node(game, 1023, &mut stats)?;
        let mut stop_reason = None;
        if self.config.root_noise_fraction > 0.0 && self.arena.node(root).is_expanded() {
            self.prepare_root_noise(root)?;
        }

        while stats.simulations < simulations && stop_reason.is_none() {
            workspace.begin_batch();
            let remaining = (simulations - stats.simulations) as usize;
            let target = remaining.min(workspace.batch_capacity());
            let mut pending_count = 0usize;
            let mut no_progress_attempts = 0usize;

            while pending_count < target && stats.simulations + (pending_count as u32) < simulations {
                match self.collect_batched_simulation(
                    game,
                    root,
                    adjudicator,
                    &mut stats,
                    workspace,
                    pending_count,
                ) {
                    Ok(BatchCollectResult::Completed) => {
                        stats.simulations = stats.simulations.saturating_add(1);
                        no_progress_attempts = 0;
                        if self.config.root_noise_fraction > 0.0
                            && self.scratch.root_noise_len == 0
                            && self.arena.node(root).is_expanded()
                        {
                            self.prepare_root_noise(root)?;
                        }
                    }
                    Ok(BatchCollectResult::Pending) => {
                        pending_count += 1;
                        no_progress_attempts = 0;
                    }
                    Ok(BatchCollectResult::Blocked) => {
                        stats.batch_stalls = stats.batch_stalls.saturating_add(1);
                        no_progress_attempts += 1;
                        if pending_count != 0 || no_progress_attempts >= target.max(1) {
                            break;
                        }
                    }
                    Err(SearchError::Arena(ArenaError::NodeCapacityExceeded)) => {
                        if stats.simulations == 0 && pending_count == 0 {
                            return Err(SearchError::Arena(ArenaError::NodeCapacityExceeded));
                        }
                        stats.resource_stops = stats.resource_stops.saturating_add(1);
                        stop_reason = Some(SearchStopReason::NodeCapacity);
                        break;
                    }
                    Err(SearchError::Arena(ArenaError::EdgeCapacityExceeded)) => {
                        if stats.simulations == 0 && pending_count == 0 {
                            return Err(SearchError::Arena(ArenaError::EdgeCapacityExceeded));
                        }
                        stats.resource_stops = stats.resource_stops.saturating_add(1);
                        stop_reason = Some(SearchStopReason::EdgeCapacity);
                        break;
                    }
                    Err(e) => {
                        self.cancel_pending_batch(workspace, pending_count);
                        return Err(e);
                    }
                }
            }

            if pending_count != 0 {
                let used_moves = workspace.move_cursor;
                let eval_result = evaluator.evaluate_batch(
                    &workspace.requests[..pending_count],
                    &workspace.moves[..used_moves],
                    &mut workspace.priors[..used_moves],
                    &mut workspace.wdls[..pending_count],
                );
                if let Err(e) = eval_result {
                    self.cancel_pending_batch(workspace, pending_count);
                    return Err(SearchError::Evaluation(e));
                }
                stats.nn_batches = stats.nn_batches.saturating_add(1);
                stats.nn_evaluations = stats
                    .nn_evaluations
                    .saturating_add(pending_count.min(u32::MAX as usize) as u32);

                let mut slot = 0usize;
                while slot < pending_count {
                    match self.finish_pending_evaluation(workspace, slot, &mut stats) {
                        Ok(()) => {
                            stats.simulations = stats.simulations.saturating_add(1);
                        }
                        Err(SearchError::Arena(ArenaError::NodeCapacityExceeded)) => {
                            self.cancel_pending_range(workspace, slot, pending_count);
                            if stats.simulations == 0 {
                                return Err(SearchError::Arena(ArenaError::NodeCapacityExceeded));
                            }
                            stats.resource_stops = stats.resource_stops.saturating_add(1);
                            stop_reason = Some(SearchStopReason::NodeCapacity);
                            break;
                        }
                        Err(SearchError::Arena(ArenaError::EdgeCapacityExceeded)) => {
                            self.cancel_pending_range(workspace, slot, pending_count);
                            if stats.simulations == 0 {
                                return Err(SearchError::Arena(ArenaError::EdgeCapacityExceeded));
                            }
                            stats.resource_stops = stats.resource_stops.saturating_add(1);
                            stop_reason = Some(SearchStopReason::EdgeCapacity);
                            break;
                        }
                        Err(e) => {
                            self.cancel_pending_range(workspace, slot, pending_count);
                            return Err(e);
                        }
                    }
                    slot += 1;
                }

                if self.config.root_noise_fraction > 0.0
                    && self.scratch.root_noise_len == 0
                    && self.arena.node(root).is_expanded()
                {
                    self.prepare_root_noise(root)?;
                }
            } else if stop_reason.is_none() && stats.simulations < simulations {
                // The only reason to have no completed or pending work is that
                // every selectable unexpanded leaf is already pending. Since no
                // pending batch exists here, that would indicate stale flags.
                return Err(SearchError::Evaluation(EvaluationError::InvalidOutput));
            }
        }

        let node = *self.arena.node(root);
        let root_value = node.mean_value();
        let decision = if let Some(outcome) = node.terminal_outcome() {
            SearchDecision::Terminal(outcome)
        } else {
            self.best_root_action(root)?
        };

        Ok(SearchResult {
            root,
            decision,
            root_value,
            stats,
            stop_reason,
        })
    }

    fn collect_batched_simulation<A: Adjudicator>(
        &mut self,
        game: &mut Game,
        root: NodeId,
        adjudicator: &mut A,
        stats: &mut SearchStats,
        workspace: &mut BatchSearchWorkspace<'_>,
        slot: usize,
    ) -> Result<BatchCollectResult, SearchError> {
        self.scratch.path_nodes[0] = root;
        let mut depth = 0usize;
        let mut current = root;

        loop {
            let node = *self.arena.node(current);
            if let Some(outcome) = node.terminal_outcome() {
                self.backup_leaf(depth, outcome.value());
                self.restore_game(game, depth);
                return Ok(BatchCollectResult::Completed);
            }

            if !node.is_expanded() && (node.flags & NODE_EVALUATING) != 0 {
                self.restore_game(game, depth);
                return Ok(BatchCollectResult::Blocked);
            }

            if depth >= self.config.max_depth as usize || depth >= MAX_SEARCH_DEPTH {
                let result = self.prepare_batched_leaf(
                    game,
                    current,
                    depth,
                    false,
                    adjudicator,
                    stats,
                    workspace,
                    slot,
                );
                self.restore_game(game, depth);
                if matches!(
                    result,
                    Ok(BatchCollectResult::Completed) | Ok(BatchCollectResult::Pending)
                ) {
                    stats.depth_cutoffs = stats.depth_cutoffs.saturating_add(1);
                }
                return result;
            }

            if !node.is_expanded() {
                let result = self.prepare_batched_leaf(
                    game,
                    current,
                    depth,
                    true,
                    adjudicator,
                    stats,
                    workspace,
                    slot,
                );
                self.restore_game(game, depth);
                return result;
            }

            if game.history().remaining_capacity() == 0 {
                let result = self.prepare_batched_leaf(
                    game,
                    current,
                    depth,
                    false,
                    adjudicator,
                    stats,
                    workspace,
                    slot,
                );
                self.restore_game(game, depth);
                if matches!(
                    result,
                    Ok(BatchCollectResult::Completed) | Ok(BatchCollectResult::Pending)
                ) {
                    stats.history_cutoffs = stats.history_cutoffs.saturating_add(1);
                }
                return result;
            }

            let edge_id = self.select_puct(current, root);
            let edge = *self.arena.edge(edge_id);
            if edge.is_draw_claim() {
                self.backup_draw_action(depth, edge_id);
                self.restore_game(game, depth);
                return Ok(BatchCollectResult::Completed);
            }

            let undo = game.play_with_undo(edge.mv);
            self.scratch.undos[depth] = undo;
            self.scratch.path_edges[depth] = edge_id;

            let child = if edge.child != INVALID_NODE {
                edge.child
            } else {
                let id = match self.get_or_create_node(game, edge.mv.order_key(), stats) {
                    Ok(id) => id,
                    Err(e) => {
                        game.undo(undo);
                        self.restore_game(game, depth);
                        return Err(e);
                    }
                };
                self.arena.edge_mut(edge_id).child = id;
                id
            };

            let mut seen = false;
            let mut i = 0usize;
            while i <= depth {
                if self.scratch.path_nodes[i] == child {
                    seen = true;
                    break;
                }
                i += 1;
            }
            if seen {
                stats.cycle_draws = stats.cycle_draws.saturating_add(1);
                self.backup_cycle_draw(depth, edge_id);
                game.undo(undo);
                self.restore_game(game, depth);
                return Ok(BatchCollectResult::Completed);
            }

            depth += 1;
            self.scratch.path_nodes[depth] = child;
            current = child;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_batched_leaf<A: Adjudicator>(
        &mut self,
        game: &Game,
        node_id: NodeId,
        depth: usize,
        mut expand_node: bool,
        adjudicator: &mut A,
        stats: &mut SearchStats,
        workspace: &mut BatchSearchWorkspace<'_>,
        slot: usize,
    ) -> Result<BatchCollectResult, SearchError> {
        let move_count = generate_moves(game.position(), &mut self.scratch.moves);
        let status = game.status_with_legal_count(move_count);
        match status {
            GameStatus::Finished(result) => {
                let outcome = outcome_from_game_result(game, result);
                if expand_node {
                    self.arena.set_terminal(node_id, outcome);
                    stats.expansions = stats.expansions.saturating_add(1);
                }
                self.backup_leaf(depth, outcome.value());
                return Ok(BatchCollectResult::Completed);
            }
            GameStatus::NeedsAdjudication(reason)
                if depth > 0 && adjudicator.use_neural_leaf(reason) => {
                // Follow the normal depth-cutoff path, including NN cache and
                // virtual visit rollback. Never mark this node terminal.
                expand_node = false;
            }
            GameStatus::NeedsAdjudication(reason) => {
                let outcome = adjudicator
                    .adjudicate(game, reason)
                    .ok_or(SearchError::AdjudicationRequired(reason))?;
                if expand_node {
                    self.arena.set_terminal(node_id, outcome);
                    stats.expansions = stats.expansions.saturating_add(1);
                }
                self.backup_leaf(depth, outcome.value());
                return Ok(BatchCollectResult::Completed);
            }
            GameStatus::Ongoing | GameStatus::ClaimableDraw(_) => {}
        }

        debug_assert!(move_count > 0);
        let current_claimable = game.threefold_claim_available();
        let mut claim_words = [0u64; 4];
        if !current_claimable {
            let mut i = 0usize;
            while i < move_count {
                if game.move_creates_third_repetition(self.scratch.moves[i]) {
                    claim_words[i >> 6] |= 1u64 << (i & 63);
                }
                i += 1;
            }
        }

        let (key, search_hash) = game.search_identity();
        if let Some(wdl) = self.try_load_cached(search_hash, key, move_count, stats) {
            if expand_node {
                self.expand_from_scratch(
                    node_id,
                    move_count,
                    current_claimable,
                    claim_words,
                    stats,
                )?;
            }
            let value = wdl.value();
            let has_claim = current_claimable || claim_words.iter().any(|&w| w != 0);
            self.backup_leaf(depth, if has_claim && value < 0.0 { 0.0 } else { value });
            return Ok(BatchCollectResult::Completed);
        }

        stats.eval_cache_misses = stats.eval_cache_misses.saturating_add(1);
        let move_offset = workspace.reserve_moves(move_count)?;
        workspace.moves[move_offset..move_offset + move_count]
            .copy_from_slice(&self.scratch.moves[..move_count]);
        workspace.requests[slot] = BatchEvaluationRequest {
            state: EvaluationState::from_game(game),
            move_offset: move_offset as u32,
            move_count: move_count as u16,
            _reserved: 0,
        };
        workspace.pending[slot] = PendingEvaluation {
            node: node_id,
            search_hash,
            key,
            move_offset: move_offset as u32,
            move_count: move_count as u16,
            depth: depth as u16,
            pre_move_claims: claim_words,
            current_claimable: current_claimable as u8,
            expand_node: expand_node as u8,
            _reserved: [0; 6],
        };

        let node_base = workspace.path_node_base(slot);
        workspace.path_nodes[node_base..node_base + depth + 1]
            .copy_from_slice(&self.scratch.path_nodes[..depth + 1]);
        if depth != 0 {
            let edge_base = workspace.path_edge_base(slot);
            workspace.path_edges[edge_base..edge_base + depth]
                .copy_from_slice(&self.scratch.path_edges[..depth]);
        }

        if expand_node {
            self.arena.node_mut(node_id).flags |= NODE_EVALUATING;
        }
        self.apply_virtual_path_from_scratch(depth);
        Ok(BatchCollectResult::Pending)
    }

    fn try_load_cached(
        &mut self,
        search_hash: u64,
        key: crate::game::SearchKey,
        move_count: usize,
        stats: &mut SearchStats,
    ) -> Option<Wdl> {
        let eval = self.eval_cache.find_and_touch(search_hash, key)?;
        if eval.policy_len() != move_count {
            return None;
        }
        let cached = self.policy_arena.get(eval.policy_slot)?;
        if cached.len() != move_count {
            return None;
        }
        self.scratch.priors[..move_count].copy_from_slice(cached);
        stats.eval_cache_hits = stats.eval_cache_hits.saturating_add(1);
        Some(Wdl {
            win: eval.win,
            draw: eval.draw,
            loss: eval.loss,
        })
    }

    fn expand_from_scratch(
        &mut self,
        node_id: NodeId,
        move_count: usize,
        current_claimable: bool,
        claim_words: [u64; 4],
        stats: &mut SearchStats,
    ) -> Result<(), SearchError> {
        let mut pre_move_claims = 0usize;
        let mut w = 0usize;
        while w < 4 {
            pre_move_claims += claim_words[w].count_ones() as usize;
            w += 1;
        }
        let total_edges = move_count + current_claimable as usize + pre_move_claims;
        let range = self.arena.reserve_edges(total_edges)?;

        let mut i = 0usize;
        while i < move_count {
            let mv = self.scratch.moves[i];
            let prior = self.scratch.priors[i];
            *self.arena.edge_mut(range.first + i as u32) = MctsEdge {
                mv,
                child: INVALID_NODE,
                visits: 0,
                value_sum: 0.0,
                prior,
            };
            i += 1;
        }

        let mut virtual_index = move_count;
        if current_claimable {
            *self.arena.edge_mut(range.first + virtual_index as u32) = MctsEdge {
                mv: Move::EMPTY,
                child: DRAW_CLAIM_NODE,
                visits: 0,
                value_sum: 0.0,
                prior: 0.0,
            };
            virtual_index += 1;
        }
        i = 0;
        while i < move_count {
            if (claim_words[i >> 6] & (1u64 << (i & 63))) != 0 {
                *self.arena.edge_mut(range.first + virtual_index as u32) = MctsEdge {
                    mv: self.scratch.moves[i],
                    child: DRAW_CLAIM_NODE,
                    visits: 0,
                    value_sum: 0.0,
                    prior: 0.0,
                };
                virtual_index += 1;
            }
            i += 1;
        }
        debug_assert_eq!(virtual_index, total_edges);
        self.arena.set_expanded(node_id, range);
        stats.expansions = stats.expansions.saturating_add(1);
        Ok(())
    }

    fn expand_from_slices(
        &mut self,
        node_id: NodeId,
        moves: &[Move],
        priors: &[f32],
        current_claimable: bool,
        claim_words: [u64; 4],
        stats: &mut SearchStats,
    ) -> Result<(), SearchError> {
        debug_assert_eq!(moves.len(), priors.len());
        let mut pre_move_claims = 0usize;
        let mut w = 0usize;
        while w < 4 {
            pre_move_claims += claim_words[w].count_ones() as usize;
            w += 1;
        }
        let total_edges = moves.len() + current_claimable as usize + pre_move_claims;
        let range = self.arena.reserve_edges(total_edges)?;

        let mut i = 0usize;
        while i < moves.len() {
            *self.arena.edge_mut(range.first + i as u32) = MctsEdge {
                mv: moves[i],
                child: INVALID_NODE,
                visits: 0,
                value_sum: 0.0,
                prior: priors[i],
            };
            i += 1;
        }

        let mut virtual_index = moves.len();
        if current_claimable {
            *self.arena.edge_mut(range.first + virtual_index as u32) = MctsEdge {
                mv: Move::EMPTY,
                child: DRAW_CLAIM_NODE,
                visits: 0,
                value_sum: 0.0,
                prior: 0.0,
            };
            virtual_index += 1;
        }

        i = 0;
        while i < moves.len() {
            if (claim_words[i >> 6] & (1u64 << (i & 63))) != 0 {
                *self.arena.edge_mut(range.first + virtual_index as u32) = MctsEdge {
                    mv: moves[i],
                    child: DRAW_CLAIM_NODE,
                    visits: 0,
                    value_sum: 0.0,
                    prior: 0.0,
                };
                virtual_index += 1;
            }
            i += 1;
        }
        debug_assert_eq!(virtual_index, total_edges);
        self.arena.set_expanded(node_id, range);
        stats.expansions = stats.expansions.saturating_add(1);
        Ok(())
    }

    fn finish_pending_evaluation(
        &mut self,
        workspace: &mut BatchSearchWorkspace<'_>,
        slot: usize,
        stats: &mut SearchStats,
    ) -> Result<(), SearchError> {
        let pending = workspace.pending[slot];
        let start = pending.move_offset as usize;
        let count = pending.move_count as usize;
        let end = start + count;
        let wdl = normalize_wdl(workspace.wdls[slot])?;
        normalize_priors(&mut workspace.priors[start..end])?;
        self.store_evaluation_slice(
            pending.search_hash,
            pending.key,
            wdl,
            &workspace.priors[start..end],
        )?;

        if pending.expand_node != 0 {
            self.expand_from_slices(
                pending.node,
                &workspace.moves[start..end],
                &workspace.priors[start..end],
                pending.current_claimable != 0,
                pending.pre_move_claims,
                stats,
            )?;
            self.arena.node_mut(pending.node).flags &= !NODE_EVALUATING;
        }

        self.remove_virtual_path(workspace, slot);
        let value = wdl.value();
        let backed = if pending.has_any_claim() && value < 0.0 {
            0.0
        } else {
            value
        };
        self.backup_workspace_path(workspace, slot, backed);
        Ok(())
    }

    fn apply_virtual_path_from_scratch(&mut self, depth: usize) {
        let mut i = 0usize;
        while i <= depth {
            let node = self.scratch.path_nodes[i];
            let node_visits = self.arena.node(node).visits;
            self.arena.node_mut(node).visits = node_visits.saturating_add(1);
            if i < depth {
                let edge = self.scratch.path_edges[i];
                let edge_visits = self.arena.edge(edge).visits;
                self.arena.edge_mut(edge).visits = edge_visits.saturating_add(1);
            }
            i += 1;
        }
    }

    fn remove_virtual_path(&mut self, workspace: &BatchSearchWorkspace<'_>, slot: usize) {
        let pending = workspace.pending[slot];
        let depth = pending.depth as usize;
        let node_base = workspace.path_node_base(slot);
        let edge_base = workspace.path_edge_base(slot);
        let mut i = 0usize;
        while i <= depth {
            let node = workspace.path_nodes[node_base + i];
            let n = self.arena.node_mut(node);
            debug_assert!(n.visits > 0);
            n.visits = n.visits.saturating_sub(1);
            if i < depth {
                let edge = workspace.path_edges[edge_base + i];
                let e = self.arena.edge_mut(edge);
                debug_assert!(e.visits > 0);
                e.visits = e.visits.saturating_sub(1);
            }
            i += 1;
        }
    }

    fn backup_workspace_path(
        &mut self,
        workspace: &BatchSearchWorkspace<'_>,
        slot: usize,
        leaf_value: f32,
    ) {
        let pending = workspace.pending[slot];
        let depth = pending.depth as usize;
        let node_base = workspace.path_node_base(slot);
        let edge_base = workspace.path_edge_base(slot);
        let leaf = workspace.path_nodes[node_base + depth];
        {
            let n = self.arena.node_mut(leaf);
            n.visits = n.visits.saturating_add(1);
            n.value_sum += leaf_value;
        }

        let mut value = leaf_value;
        let mut i = depth;
        while i > 0 {
            i -= 1;
            value = -value;
            let edge = workspace.path_edges[edge_base + i];
            let e = self.arena.edge_mut(edge);
            e.visits = e.visits.saturating_add(1);
            e.value_sum += value;

            let node = workspace.path_nodes[node_base + i];
            let n = self.arena.node_mut(node);
            n.visits = n.visits.saturating_add(1);
            n.value_sum += value;
        }
    }

    fn cancel_pending_batch(&mut self, workspace: &BatchSearchWorkspace<'_>, count: usize) {
        self.cancel_pending_range(workspace, 0, count);
    }

    fn cancel_pending_range(
        &mut self,
        workspace: &BatchSearchWorkspace<'_>,
        start: usize,
        end: usize,
    ) {
        let mut slot = start;
        while slot < end {
            let pending = workspace.pending[slot];
            if pending.expand_node != 0 && pending.node != INVALID_NODE {
                self.arena.node_mut(pending.node).flags &= !NODE_EVALUATING;
            }
            self.remove_virtual_path(workspace, slot);
            slot += 1;
        }
    }

    fn store_evaluation_slice(
        &mut self,
        search_hash: u64,
        key: crate::game::SearchKey,
        wdl: Wdl,
        priors: &[f32],
    ) -> Result<(), SearchError> {
        let handle = match self.policy_arena.alloc_copy(priors) {
            Ok(h) => h,
            Err(PolicyArenaError::CapacityExceeded) => {
                self.storage_stats.peak_policy_values = self.storage_stats.peak_policy_values.max(self.policy_arena.len());
                self.storage_stats.policy_resets = self.storage_stats.policy_resets.saturating_add(1);
                self.eval_cache.clear();
                self.policy_arena.clear();
                self.policy_arena
                    .alloc_copy(priors)
                    .map_err(|_| SearchError::PolicyArenaTooSmall)?
            }
            Err(PolicyArenaError::TooManyMoves) => return Err(SearchError::PolicyArenaTooSmall),
        };
        if self.eval_cache.insert(
            search_hash,
            key,
            EvaluationPayload {
                win: wdl.win,
                draw: wdl.draw,
                loss: wdl.loss,
                policy_slot: handle,
            },
        ) == InsertResult::Replaced {
            self.storage_stats.eval_replacements = self.storage_stats.eval_replacements.saturating_add(1);
        }
        Ok(())
    }

    fn get_or_create_node(
        &mut self,
        game: &Game,
        priority: u16,
        stats: &mut SearchStats,
    ) -> Result<NodeId, SearchError> {
        let (key, hash) = game.search_identity();
        if let Some(node) = self.tt.find_and_touch(hash, key, priority) {
            stats.tt_hits = stats.tt_hits.saturating_add(1);
            return Ok(node);
        }
        stats.tt_misses = stats.tt_misses.saturating_add(1);
        let node = self.arena.alloc_node()?;
        if self.tt.insert(hash, key, node, priority) == InsertResult::Replaced {
            self.storage_stats.tt_replacements = self.storage_stats.tt_replacements.saturating_add(1);
        }
        Ok(node)
    }

    fn simulate<E: Evaluator, A: Adjudicator>(
        &mut self,
        game: &mut Game,
        root: NodeId,
        evaluator: &mut E,
        adjudicator: &mut A,
        stats: &mut SearchStats,
    ) -> Result<(), SearchError> {
        self.scratch.path_nodes[0] = root;
        let mut depth = 0usize;
        let mut current = root;

        loop {
            // Known terminal nodes must be honored even exactly at the configured
            // depth boundary.
            let node = *self.arena.node(current);
            if let Some(outcome) = node.terminal_outcome() {
                self.backup_leaf(depth, outcome.value());
                self.restore_game(game, depth);
                return Ok(());
            }

            if depth >= self.config.max_depth as usize || depth >= MAX_SEARCH_DEPTH {
                let value = match self.evaluate_cutoff(game, depth, evaluator, adjudicator, stats) {
                    Ok(v) => v,
                    Err(e) => {
                        self.restore_game(game, depth);
                        return Err(e);
                    }
                };
                stats.depth_cutoffs = stats.depth_cutoffs.saturating_add(1);
                self.backup_leaf(depth, value);
                self.restore_game(game, depth);
                return Ok(());
            }

            if !node.is_expanded() {
                let value = match self.expand_node(game, current, depth, evaluator, adjudicator, stats) {
                    Ok(v) => v,
                    Err(e) => {
                        self.restore_game(game, depth);
                        return Err(e);
                    }
                };
                self.backup_leaf(depth, value);
                self.restore_game(game, depth);
                return Ok(());
            }

            // History capacity is an implementation budget, not a game result.
            // Evaluate the current state as a leaf and keep accumulated search
            // statistics instead of aborting the complete search.
            if game.history().remaining_capacity() == 0 {
                let value = match self.evaluate_cutoff(game, depth, evaluator, adjudicator, stats) {
                    Ok(v) => v,
                    Err(e) => {
                        self.restore_game(game, depth);
                        return Err(e);
                    }
                };
                stats.history_cutoffs = stats.history_cutoffs.saturating_add(1);
                self.backup_leaf(depth, value);
                self.restore_game(game, depth);
                return Ok(());
            }

            let edge_id = self.select_puct(current, root);
            let edge = *self.arena.edge(edge_id);

            // Virtual exact draw claims have no child state. They cover both an
            // already repeated current position and a declared move that would
            // create the third repetition.
            if edge.is_draw_claim() {
                self.backup_draw_action(depth, edge_id);
                self.restore_game(game, depth);
                return Ok(());
            }

            let undo = game.play_with_undo(edge.mv);
            self.scratch.undos[depth] = undo;
            self.scratch.path_edges[depth] = edge_id;

            let child = if edge.child != INVALID_NODE {
                edge.child
            } else {
                let id = match self.get_or_create_node(game, edge.mv.order_key(), stats) {
                    Ok(id) => id,
                    Err(e) => {
                        game.undo(undo);
                        self.restore_game(game, depth);
                        return Err(e);
                    }
                };
                self.arena.edge_mut(edge_id).child = id;
                id
            };

            // MCTS with transpositions is a graph. Never follow a cycle on the
            // same simulation path indefinitely; exact rule-state tracking still
            // governs real repetition claims.
            let mut seen = false;
            let mut i = 0usize;
            while i <= depth {
                if self.scratch.path_nodes[i] == child {
                    seen = true;
                    break;
                }
                i += 1;
            }
            if seen {
                stats.cycle_draws = stats.cycle_draws.saturating_add(1);
                self.backup_cycle_draw(depth, edge_id);
                game.undo(undo);
                self.restore_game(game, depth);
                return Ok(());
            }

            depth += 1;
            self.scratch.path_nodes[depth] = child;
            current = child;
        }
    }

    fn expand_node<E: Evaluator, A: Adjudicator>(
        &mut self,
        game: &Game,
        node_id: NodeId,
        depth: usize,
        evaluator: &mut E,
        adjudicator: &mut A,
        stats: &mut SearchStats,
    ) -> Result<f32, SearchError> {
        let move_count = generate_moves(game.position(), &mut self.scratch.moves);
        let status = game.status_with_legal_count(move_count);

        match status {
            GameStatus::Finished(result) => {
                let outcome = outcome_from_game_result(game, result);
                self.arena.set_terminal(node_id, outcome);
                stats.expansions = stats.expansions.saturating_add(1);
                return Ok(outcome.value());
            }
            GameStatus::NeedsAdjudication(reason)
                if depth > 0 && adjudicator.use_neural_leaf(reason) => {
                return self.neural_cutoff(game, evaluator, move_count, stats);
            }
            GameStatus::NeedsAdjudication(reason) => {
                let outcome = adjudicator
                    .adjudicate(game, reason)
                    .ok_or(SearchError::AdjudicationRequired(reason))?;
                self.arena.set_terminal(node_id, outcome);
                stats.expansions = stats.expansions.saturating_add(1);
                return Ok(outcome.value());
            }
            GameStatus::Ongoing | GameStatus::ClaimableDraw(_) => {}
        }

        debug_assert!(move_count > 0);
        let current_claimable = matches!(status, GameStatus::ClaimableDraw(_));
        let mut pre_move_claims = 0usize;
        let mut i = 0usize;
        // Once the current position itself can be claimed, extra declared-move
        // draw actions are semantically redundant and only enlarge the PUCT fanout.
        if !current_claimable {
            while i < move_count {
                pre_move_claims +=
                    game.move_creates_third_repetition(self.scratch.moves[i]) as usize;
                i += 1;
            }
        }

        let wdl = self.load_or_evaluate(game, evaluator, move_count, stats)?;

        let total_edges = move_count + current_claimable as usize + pre_move_claims;
        let range = self.arena.reserve_edges(total_edges)?;

        i = 0;
        while i < move_count {
            let e = self.arena.edge_mut(range.first + i as u32);
            *e = MctsEdge {
                mv: self.scratch.moves[i],
                child: INVALID_NODE,
                visits: 0,
                value_sum: 0.0,
                prior: self.scratch.priors[i],
            };
            i += 1;
        }

        let mut virtual_index = move_count;
        if current_claimable {
            let e = self.arena.edge_mut(range.first + virtual_index as u32);
            *e = MctsEdge {
                mv: Move::EMPTY,
                child: DRAW_CLAIM_NODE,
                visits: 0,
                value_sum: 0.0,
                prior: 0.0,
            };
            virtual_index += 1;
        }

        // A player may claim before executing a declared legal move that would
        // create the third occurrence. Keep this distinct from actually making
        // the same board move: one action ends immediately in a draw, the other
        // hands the resulting position to the opponent.
        if pre_move_claims != 0 {
            i = 0;
            while i < move_count {
                let mv = self.scratch.moves[i];
                if game.move_creates_third_repetition(mv) {
                    let e = self.arena.edge_mut(range.first + virtual_index as u32);
                    *e = MctsEdge {
                        mv,
                        child: DRAW_CLAIM_NODE,
                        visits: 0,
                        value_sum: 0.0,
                        prior: 0.0,
                    };
                    virtual_index += 1;
                }
                i += 1;
            }
        }
        debug_assert_eq!(virtual_index, total_edges);

        self.arena.set_expanded(node_id, range);
        stats.expansions = stats.expansions.saturating_add(1);

        // Any exact draw claim available to the player bounds the state value
        // from below by zero.
        let value = wdl.value();
        let has_claim = current_claimable || pre_move_claims != 0;
        Ok(if has_claim && value < 0.0 { 0.0 } else { value })
    }

    /// Evaluation path shared by regular expansion and artificial search
    /// cutoffs. On a cache hit priors are already normalized; on a miss they are
    /// normalized exactly once before both storage and consumption.
    fn load_or_evaluate<E: Evaluator>(
        &mut self,
        game: &Game,
        evaluator: &mut E,
        move_count: usize,
        stats: &mut SearchStats,
    ) -> Result<Wdl, SearchError> {
        let (key, search_hash) = game.search_identity();

        if let Some(eval) = self.eval_cache.find_and_touch(search_hash, key) {
            if eval.policy_len() == move_count {
                if let Some(cached) = self.policy_arena.get(eval.policy_slot) {
                    if cached.len() == move_count {
                        let mut i = 0usize;
                        while i < move_count {
                            self.scratch.priors[i] = cached[i];
                            i += 1;
                        }
                        stats.eval_cache_hits = stats.eval_cache_hits.saturating_add(1);
                        return Ok(Wdl {
                            win: eval.win,
                            draw: eval.draw,
                            loss: eval.loss,
                        });
                    }
                }
            }
        }

        stats.eval_cache_misses = stats.eval_cache_misses.saturating_add(1);
        let wdl = evaluator.evaluate(
            game,
            &self.scratch.moves[..move_count],
            &mut self.scratch.priors[..move_count],
        )?;
        let wdl = normalize_wdl(wdl)?;
        normalize_priors(&mut self.scratch.priors[..move_count])?;
        self.store_evaluation(search_hash, key, wdl, move_count)?;
        Ok(wdl)
    }

    /// Value-only evaluation used at configured depth/history boundaries. It
    /// still checks exact terminal/adjudication rules first; a cutoff is never
    /// silently treated as a draw.
    fn evaluate_cutoff<E: Evaluator, A: Adjudicator>(
        &mut self,
        game: &Game,
        depth: usize,
        evaluator: &mut E,
        adjudicator: &mut A,
        stats: &mut SearchStats,
    ) -> Result<f32, SearchError> {
        let move_count = generate_moves(game.position(), &mut self.scratch.moves);
        let status = game.status_with_legal_count(move_count);
        match status {
            GameStatus::Finished(result) => {
                return Ok(outcome_from_game_result(game, result).value());
            }
            GameStatus::NeedsAdjudication(reason)
                if depth > 0 && adjudicator.use_neural_leaf(reason) => {}
            GameStatus::NeedsAdjudication(reason) => {
                return adjudicator
                    .adjudicate(game, reason)
                    .map(SearchOutcome::value)
                    .ok_or(SearchError::AdjudicationRequired(reason));
            }
            GameStatus::Ongoing | GameStatus::ClaimableDraw(_) => {}
        }

        debug_assert!(move_count > 0);
        self.neural_cutoff(game, evaluator, move_count, stats)
    }

    fn neural_cutoff<E: Evaluator>(
        &mut self, game: &Game, evaluator: &mut E, move_count: usize, stats: &mut SearchStats,
    ) -> Result<f32, SearchError> {
        let wdl = self.load_or_evaluate(game, evaluator, move_count, stats)?;
        let mut claimable = game.threefold_claim_available();
        if !claimable {
            let mut i = 0usize;
            while i < move_count {
                if game.move_creates_third_repetition(self.scratch.moves[i]) {
                    claimable = true;
                    break;
                }
                i += 1;
            }
        }
        let value = wdl.value();
        Ok(if claimable && value < 0.0 { 0.0 } else { value })
    }

    fn store_evaluation(
        &mut self,
        search_hash: u64,
        key: crate::game::SearchKey,
        wdl: Wdl,
        move_count: usize,
    ) -> Result<(), SearchError> {
        let priors = &self.scratch.priors[..move_count];
        let handle = match self.policy_arena.alloc_copy(priors) {
            Ok(h) => h,
            Err(PolicyArenaError::CapacityExceeded) => {
                // Policy handles and eval entries are coupled. Clearing both is
                // correctness-preserving; expanded nodes already own their priors.
                self.storage_stats.peak_policy_values = self.storage_stats.peak_policy_values.max(self.policy_arena.len());
                self.storage_stats.policy_resets = self.storage_stats.policy_resets.saturating_add(1);
                self.eval_cache.clear();
                self.policy_arena.clear();
                self.policy_arena
                    .alloc_copy(priors)
                    .map_err(|_| SearchError::PolicyArenaTooSmall)?
            }
            Err(PolicyArenaError::TooManyMoves) => return Err(SearchError::PolicyArenaTooSmall),
        };
        if self.eval_cache.insert(
            search_hash,
            key,
            EvaluationPayload {
                win: wdl.win,
                draw: wdl.draw,
                loss: wdl.loss,
                policy_slot: handle,
            },
        ) == InsertResult::Replaced {
            self.storage_stats.eval_replacements = self.storage_stats.eval_replacements.saturating_add(1);
        }
        Ok(())
    }

    #[inline]
    fn select_puct(&self, node_id: NodeId, root: NodeId) -> EdgeId {
        let node = *self.arena.node(node_id);
        debug_assert!(node.edge_count > 0);
        let exploration_base = self.config.cpuct * (node.visits as f32 + 1.0).sqrt();
        let start = node.first_edge as usize;
        let end = start + node.edge_count as usize;
        let edges = &self.arena.edges[start..end];
        let use_root_noise = node_id == root
            && self.config.root_noise_fraction > 0.0
            && self.scratch.root_noise_len != 0;
        let eps = self.config.root_noise_fraction;

        let mut best_offset = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        let mut best_order = 0u16;
        let mut i = 0usize;
        while i < edges.len() {
            let e = edges[i];
            let q = e.mean_value();
            let prior = if use_root_noise && i < self.scratch.root_noise_len as usize {
                (1.0 - eps) * e.prior + eps * self.scratch.root_noise[i]
            } else {
                e.prior
            };
            let u = exploration_base * prior / (1.0 + e.visits as f32);
            let score = q + u;
            let order = e.mv.order_key();
            if score > best_score || (score == best_score && order > best_order) {
                best_offset = i;
                best_score = score;
                best_order = order;
            }
            i += 1;
        }
        node.first_edge + best_offset as u32
    }

    fn backup_leaf(&mut self, depth: usize, leaf_value: f32) {
        let leaf = self.scratch.path_nodes[depth];
        {
            let n = self.arena.node_mut(leaf);
            n.visits = n.visits.saturating_add(1);
            n.value_sum += leaf_value;
        }

        let mut value = leaf_value;
        let mut i = depth;
        while i > 0 {
            i -= 1;
            value = -value;
            let edge_id = self.scratch.path_edges[i];
            let e = self.arena.edge_mut(edge_id);
            e.visits = e.visits.saturating_add(1);
            e.value_sum += value;

            let node_id = self.scratch.path_nodes[i];
            let n = self.arena.node_mut(node_id);
            n.visits = n.visits.saturating_add(1);
            n.value_sum += value;
        }
    }

    /// Backup an exact draw action that has no child node (threefold claim).
    fn backup_draw_action(&mut self, depth: usize, claim_edge: EdgeId) {
        let e = self.arena.edge_mut(claim_edge);
        e.visits = e.visits.saturating_add(1);

        let mut i = depth + 1;
        while i > 0 {
            i -= 1;
            let node_id = self.scratch.path_nodes[i];
            let n = self.arena.node_mut(node_id);
            n.visits = n.visits.saturating_add(1);
            if i > 0 {
                let path_edge = self.scratch.path_edges[i - 1];
                let pe = self.arena.edge_mut(path_edge);
                pe.visits = pe.visits.saturating_add(1);
            }
        }
    }

    /// Backup an edge that would re-enter a node already on this simulation path.
    fn backup_cycle_draw(&mut self, depth: usize, cycle_edge: EdgeId) {
        let e = self.arena.edge_mut(cycle_edge);
        e.visits = e.visits.saturating_add(1);

        let mut i = depth + 1;
        while i > 0 {
            i -= 1;
            let node_id = self.scratch.path_nodes[i];
            let n = self.arena.node_mut(node_id);
            n.visits = n.visits.saturating_add(1);
            if i > 0 {
                let path_edge = self.scratch.path_edges[i - 1];
                let pe = self.arena.edge_mut(path_edge);
                pe.visits = pe.visits.saturating_add(1);
            }
        }
    }

    #[inline]
    fn restore_game(&mut self, game: &mut Game, mut depth: usize) {
        while depth > 0 {
            depth -= 1;
            game.undo(self.scratch.undos[depth]);
        }
    }

    fn best_root_action(&self, root: NodeId) -> Result<SearchDecision, SearchError> {
        let node = *self.arena.node(root);
        if node.edge_count == 0 {
            return Err(SearchError::NoRootAction);
        }

        let mut best_id = node.first_edge;
        let mut best_visits = 0u32;
        let mut best_prior = -1.0f32;
        let mut best_order = 0u16;
        let end = node.first_edge + node.edge_count as u32;
        let mut id = node.first_edge;
        while id < end {
            let e = *self.arena.edge(id);
            let order = e.mv.order_key();
            if e.visits > best_visits
                || (e.visits == best_visits && e.prior > best_prior)
                || (e.visits == best_visits && e.prior == best_prior && order > best_order)
            {
                best_id = id;
                best_visits = e.visits;
                best_prior = e.prior;
                best_order = order;
            }
            id += 1;
        }

        let best = *self.arena.edge(best_id);
        if best.is_current_position_draw_claim() {
            Ok(SearchDecision::ClaimDraw)
        } else if best.is_pre_move_draw_claim() {
            Ok(SearchDecision::ClaimDrawByMove(best.mv))
        } else {
            Ok(SearchDecision::Move(best.mv))
        }
    }
}

#[inline]
fn outcome_from_game_result(game: &Game, result: GameResult) -> SearchOutcome {
    match result {
        GameResult::Draw(_) => SearchOutcome::Draw,
        GameResult::Win(winner) => {
            if winner == game.position().side_to_move {
                SearchOutcome::Win
            } else {
                SearchOutcome::Loss
            }
        }
    }
}

#[inline]
fn normalize_wdl(wdl: Wdl) -> Result<Wdl, EvaluationError> {
    if !wdl.win.is_finite()
        || !wdl.draw.is_finite()
        || !wdl.loss.is_finite()
        || wdl.win < 0.0
        || wdl.draw < 0.0
        || wdl.loss < 0.0
    {
        return Err(EvaluationError::InvalidOutput);
    }

    // f64 intermediate arithmetic prevents a tiny positive f32 sum from
    // overflowing when inverted (for example ~1e-40).
    let win = wdl.win as f64;
    let draw = wdl.draw as f64;
    let loss = wdl.loss as f64;
    let sum = win + draw + loss;
    if !sum.is_finite() || sum <= 0.0 {
        return Err(EvaluationError::InvalidOutput);
    }

    let out = Wdl {
        win: (win / sum) as f32,
        draw: (draw / sum) as f32,
        loss: (loss / sum) as f32,
    };
    if !out.win.is_finite() || !out.draw.is_finite() || !out.loss.is_finite() {
        return Err(EvaluationError::InvalidOutput);
    }
    Ok(out)
}

#[inline]
fn normalize_priors(priors: &mut [f32]) -> Result<(), EvaluationError> {
    if priors.is_empty() {
        return Err(EvaluationError::InvalidOutput);
    }

    let mut sum = 0.0f64;
    let mut i = 0usize;
    while i < priors.len() {
        let p = priors[i];
        if !p.is_finite() || p < 0.0 {
            return Err(EvaluationError::InvalidOutput);
        }
        sum += p as f64;
        i += 1;
    }
    if !sum.is_finite() {
        return Err(EvaluationError::InvalidOutput);
    }
    if sum == 0.0 {
        let uniform = 1.0 / priors.len() as f32;
        i = 0;
        while i < priors.len() {
            priors[i] = uniform;
            i += 1;
        }
        return Ok(());
    }

    i = 0;
    while i < priors.len() {
        priors[i] = ((priors[i] as f64) / sum) as f32;
        if !priors[i].is_finite() {
            return Err(EvaluationError::InvalidOutput);
        }
        i += 1;
    }
    Ok(())
}

/// Midpoints of 2^52 bins. With 53 bits the largest midpoint rounds to 1.
pub(crate) fn open_unit(raw: u64) -> f64 {
    ((raw >> 12) as f64 + 0.5) * (1.0 / 4503599627370496.0)
}

#[test]
fn sampling_endpoints_are_excluded() {
    assert!(open_unit(0) > 0.0);
    assert!(open_unit(u64::MAX) < 1.0);
}
