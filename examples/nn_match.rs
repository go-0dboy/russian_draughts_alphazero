use std::fs::File;
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread;
use std::time::Instant;

use russian_draughts_engine::{
    best_cpu_backend, generate_moves, load_model, BatchEvaluationRequest, BatchSearchWorkspace,
    CpuNetwork, EvalBucket, Game, MctsConfig, MctsEdge, MctsEngine, MctsNode, MctsScratch,
    ModelHeader, Move, NoAdjudicator, PendingEvaluation, SearchDecision, SearchError,
    SearchOutcome, Side, TtBucket, Wdl, DEFAULT_MOVE_BUFFER_CAPACITY, INVALID_EDGE, INVALID_NODE,
    MAX_GAME_PLIES, MAX_SEARCH_DEPTH, NN_WEIGHT_COUNT,
};

const BATCH: usize = 8;
const MAX_OPENING_PLIES: usize = 16;
const ARENA_THREAD_STACK_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArenaOutcome {
    AWin,
    Draw,
    BWin,
    Aborted,
}

#[derive(Clone, Copy, Debug)]
struct PairResult {
    pair: u32,
    games: [ArenaOutcome; 2],
}


#[inline]
const fn outcome_code(outcome: ArenaOutcome) -> u8 {
    match outcome {
        ArenaOutcome::AWin => 1,
        ArenaOutcome::Draw => 2,
        ArenaOutcome::BWin => 3,
        ArenaOutcome::Aborted => 4,
    }
}

fn result_checksum(results: &[PairResult]) -> u64 {
    // Deterministic FNV-1a over sorted pair ids and outcomes. This is not a
    // security checksum; it is a compact reproducibility marker for A/B runs
    // with different pair-worker counts.
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for result in results {
        for byte in result.pair.to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
        for outcome in result.games {
            hash ^= outcome_code(outcome) as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    hash
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

fn make_opening(seed: u64, plies: usize, out: &mut [Move; MAX_OPENING_PLIES]) -> usize {
    let mut rng = Rng::new(seed);
    let mut game = Game::initial();
    let mut count = 0usize;
    while count < plies.min(MAX_OPENING_PLIES) {
        let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
        let n = generate_moves(game.position(), &mut moves);
        if n == 0 {
            break;
        }
        let mv = moves[(rng.next() as usize) % n];
        out[count] = mv;
        count += 1;
        game.play(mv);
    }
    count
}

fn map_terminal(outcome: SearchOutcome, side_to_move: Side, a_side: Side) -> ArenaOutcome {
    match outcome {
        SearchOutcome::Draw => ArenaOutcome::Draw,
        SearchOutcome::Win => {
            if side_to_move == a_side {
                ArenaOutcome::AWin
            } else {
                ArenaOutcome::BWin
            }
        }
        SearchOutcome::Loss => {
            if side_to_move == a_side {
                ArenaOutcome::BWin
            } else {
                ArenaOutcome::AWin
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_pair_worker(
    worker_id: usize,
    next_pair: &AtomicU32,
    game_pairs: u32,
    aw: &[f32],
    ah: ModelHeader,
    bw: &[f32],
    bh: ModelHeader,
    simulations: u32,
    opening_plies: usize,
    seed: u64,
) -> Vec<PairResult> {
    // Every worker owns all mutable inference/search state. Model weights are
    // immutable and therefore safely shared by reference between workers.
    let mut a_eval = CpuNetwork::new(aw, ah).expect("cannot construct model A");
    let mut b_eval = CpuNetwork::new(bw, bh).expect("cannot construct model B");

    let mut a_nodes = vec![MctsNode::EMPTY; 32768];
    let mut a_edges = vec![MctsEdge::EMPTY; 262144];
    let mut a_tt = vec![TtBucket::EMPTY; 16384];
    let mut a_cache = vec![EvalBucket::EMPTY; 8192];
    let mut a_policy = vec![0.0f32; 524288];
    let mut a_scratch = MctsScratch::new();
    let config = MctsConfig {
        root_noise_fraction: 0.0,
        ..MctsConfig::default()
    };
    let mut a_engine = MctsEngine::new(
        &mut a_nodes,
        &mut a_edges,
        &mut a_tt,
        &mut a_cache,
        &mut a_policy,
        &mut a_scratch,
        config,
    );

    let mut b_nodes = vec![MctsNode::EMPTY; 32768];
    let mut b_edges = vec![MctsEdge::EMPTY; 262144];
    let mut b_tt = vec![TtBucket::EMPTY; 16384];
    let mut b_cache = vec![EvalBucket::EMPTY; 8192];
    let mut b_policy = vec![0.0f32; 524288];
    let mut b_scratch = MctsScratch::new();
    let mut b_engine = MctsEngine::new(
        &mut b_nodes,
        &mut b_edges,
        &mut b_tt,
        &mut b_cache,
        &mut b_policy,
        &mut b_scratch,
        config,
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
    .expect("invalid workspace");
    let mut adjudicator = NoAdjudicator;
    let mut results = Vec::new();

    loop {
        let pair = next_pair.fetch_add(1, Ordering::Relaxed);
        if pair >= game_pairs {
            break;
        }

        let mut opening = [Move::EMPTY; MAX_OPENING_PLIES];
        let opening_len = make_opening(
            seed ^ (pair as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            opening_plies,
            &mut opening,
        );
        let mut games = [ArenaOutcome::Aborted; 2];

        for swap in 0..2usize {
            let a_side = if swap == 0 { Side::White } else { Side::Black };
            // PolicyArena/EvalCache are bounded append-only structures. Start
            // every independent arena game from a clean cache lifetime.
            a_engine.reset();
            b_engine.reset();
            let mut game = Game::initial();
            for &mv in &opening[..opening_len] {
                game.play(mv);
            }
            let mut outcome = ArenaOutcome::Aborted;

            for _ply in opening_len..MAX_GAME_PLIES {
                let side = game.position().side_to_move;
                let search = if side == a_side {
                    a_engine.reset_search_graph();
                    a_engine.search_batched(
                        &mut game,
                        &mut a_eval,
                        &mut adjudicator,
                        simulations,
                        &mut workspace,
                    )
                } else {
                    b_engine.reset_search_graph();
                    b_engine.search_batched(
                        &mut game,
                        &mut b_eval,
                        &mut adjudicator,
                        simulations,
                        &mut workspace,
                    )
                };

                let result = match search {
                    Ok(r) if r.stop_reason.is_none() => r,
                    Ok(_) => {
                        outcome = ArenaOutcome::Aborted;
                        break;
                    }
                    Err(SearchError::AdjudicationRequired(_)) => {
                        outcome = ArenaOutcome::Aborted;
                        break;
                    }
                    Err(e) => {
                        eprintln!(
                            "воркер {worker_id:02}, пара {pair:03}: ошибка поиска: {:?}",
                            e
                        );
                        outcome = ArenaOutcome::Aborted;
                        break;
                    }
                };

                match result.decision {
                    SearchDecision::Move(mv) => game.play(mv),
                    SearchDecision::ClaimDraw | SearchDecision::ClaimDrawByMove(_) => {
                        outcome = ArenaOutcome::Draw;
                        break;
                    }
                    SearchDecision::Terminal(t) => {
                        outcome = map_terminal(t, side, a_side);
                        break;
                    }
                }
            }

            games[swap] = outcome;
        }

        println!(
            "воркер {worker_id:02}, пара {pair:03}: партия 0={:?} (A=White), партия 1={:?} (A=Black)",
            games[0], games[1]
        );
        results.push(PairResult { pair, games });
    }

    results
}

fn main() {
    let a_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/bootstrap_a2_v1.rdnn".to_string());
    let b_path = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "models/bootstrap_a2_v1.rdnn".to_string());
    let simulations: u32 = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(800);
    let game_pairs: u32 = std::env::args()
        .nth(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let opening_plies: usize = std::env::args()
        .nth(5)
        .and_then(|s| s.parse().ok())
        .unwrap_or(4)
        .min(MAX_OPENING_PLIES);
    let seed: u64 = std::env::args()
        .nth(6)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0xA11C_E55D_2026_0922);
    let requested_pair_workers: usize = std::env::args()
        .nth(7)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);
    let pair_workers = requested_pair_workers.min(game_pairs.max(1) as usize);

    let mut aw = vec![0.0f32; NN_WEIGHT_COUNT];
    let mut bw = vec![0.0f32; NN_WEIGHT_COUNT];
    let ah = load_model(
        &mut File::open(&a_path).expect("cannot open model A"),
        &mut aw,
    )
    .expect("invalid model A");
    let bh = load_model(
        &mut File::open(&b_path).expect("cannot open model B"),
        &mut bw,
    )
    .expect("invalid model B");

    let started = Instant::now();
    let next_pair = AtomicU32::new(0);
    let aw = aw.as_slice();
    let bw = bw.as_slice();

    let mut pair_results = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(pair_workers);
        for worker_id in 0..pair_workers {
            let next_pair = &next_pair;
            let builder = thread::Builder::new()
                .name(format!("arena-pair-{worker_id:02}"))
                .stack_size(ARENA_THREAD_STACK_BYTES);
            handles.push(
                builder
                    .spawn_scoped(scope, move || {
                        run_pair_worker(
                            worker_id,
                            next_pair,
                            game_pairs,
                            aw,
                            ah,
                            bw,
                            bh,
                            simulations,
                            opening_plies,
                            seed,
                        )
                    })
                    .expect("cannot spawn arena pair worker"),
            );
        }

        let mut collected = Vec::with_capacity(game_pairs as usize);
        for handle in handles {
            collected.extend(handle.join().expect("arena pair worker panicked"));
        }
        collected
    });

    // Scheduling order is intentionally irrelevant to arena semantics. Sort by
    // pair id before aggregation so the final report is deterministic.
    pair_results.sort_unstable_by_key(|r| r.pair);

    let mut a_wins = 0u32;
    let mut b_wins = 0u32;
    let mut draws = 0u32;
    let mut aborted = 0u32;
    let mut completed_pairs = 0u32;
    let mut pair_score_sum = 0.0f64;

    for result in &pair_results {
        let mut pair_score = 0.0f64;
        let mut pair_complete = true;
        for &outcome in &result.games {
            match outcome {
                ArenaOutcome::AWin => {
                    a_wins += 1;
                    pair_score += 1.0;
                }
                ArenaOutcome::BWin => b_wins += 1,
                ArenaOutcome::Draw => {
                    draws += 1;
                    pair_score += 0.5;
                }
                ArenaOutcome::Aborted => {
                    aborted += 1;
                    pair_complete = false;
                }
            }
        }
        if pair_complete {
            completed_pairs += 1;
            pair_score_sum += pair_score * 0.5;
        }
    }

    let checksum = result_checksum(&pair_results);
    let backend = best_cpu_backend().name();
    println!("Арена NN русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    println!(
        "Модель A           : {a_path} (v{}, {backend})",
        ah.model_version
    );
    println!(
        "Модель B           : {b_path} (v{}, {backend})",
        bh.model_version
    );
    println!("Симуляций/ход      : {simulations}");
    println!("Ходов дебюта       : {opening_plies}");
    println!("Начальный seed      : 0x{seed:016x}");
    println!("Параллельных пар   : {pair_workers}");
    println!("Парных партий      : {}", game_pairs * 2);
    println!("Победы A / ничьи / победы B: {a_wins} / {draws} / {b_wins}");
    println!("Прервано           : {aborted}");
    println!("Checksum результатов: 0x{checksum:016x}");
    if completed_pairs != 0 {
        let n = completed_pairs as f64;
        let mean = pair_score_sum / n;
        // Wilson-style interval over paired scores. Pair scores are bounded in
        // [0,1] and may be fractional because of draws. Unlike the old normal
        // interval this never degenerates to [1,1] after a finite perfect run.
        let z = 1.959963984540054f64;
        let z2 = z * z;
        let denom = 1.0 + z2 / n;
        let center = (mean + z2 / (2.0 * n)) / denom;
        let half = z
            * ((mean * (1.0 - mean) / n + z2 / (4.0 * n * n)).max(0.0)).sqrt()
            / denom;
        println!("Парный счёт A       : {:.3}", mean);
        println!(
            "95% интервал Wilson: [{:.3}, {:.3}] ({} полных пар)",
            (center - half).max(0.0),
            (center + half).min(1.0),
            completed_pairs
        );
    }
    println!("Общее время        : {:.3} с", started.elapsed().as_secs_f64());
}
