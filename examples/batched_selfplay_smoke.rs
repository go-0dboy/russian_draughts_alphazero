use std::time::Instant;

use russian_draughts_engine::{
    run_self_play_batched, BatchEvaluationRequest, BatchSearchWorkspace, EvalBucket, Game,
    MctsConfig, MctsEdge, MctsEngine, MctsNode, MctsScratch, Move, NoAdjudicator,
    PendingEvaluation, PolicyTarget, SelfPlayBuffer, SelfPlayConfig, TrainingSample, TtBucket,
    UniformBatchEvaluator, Wdl, DEFAULT_MOVE_BUFFER_CAPACITY, INVALID_EDGE, INVALID_NODE,
    MAX_SEARCH_DEPTH,
};

const BATCH: usize = 8;

fn main() {
    let simulations: u32 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let max_plies: u16 = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);

    let mut nodes = [MctsNode::EMPTY; 8192];
    let mut edges = [MctsEdge::EMPTY; 65536];
    let mut tt = [TtBucket::EMPTY; 4096];
    let mut eval = [EvalBucket::EMPTY; 2048];
    let mut policy_cache = [0.0f32; 131072];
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
    .expect("invalid batch workspace");

    let mut samples = [TrainingSample::EMPTY; 64];
    let mut targets = [PolicyTarget::EMPTY; 4096];
    let mut buffer = SelfPlayBuffer::new(&mut samples, &mut targets);
    let mut game = Game::initial();
    let mut evaluator = UniformBatchEvaluator;
    let mut adjudicator = NoAdjudicator;

    let started = Instant::now();
    let result = run_self_play_batched(
        &mut engine,
        &mut game,
        &mut evaluator,
        &mut adjudicator,
        &mut buffer,
        &mut workspace,
        SelfPlayConfig {
            simulations_per_move: simulations,
            max_plies,
            ..SelfPlayConfig::default()
        },
    )
    .expect("batched self-play failed");
    let elapsed = started.elapsed();
    println!("Проверка пакетного self-play русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("Ёмкость пакета    : {BATCH}");
    println!("Симуляций/ход    : {simulations}");
    println!("Максимум ходов   : {max_plies}");
    println!("Сыграно ходов    : {}", result.plies);
    println!("Остановка        : {:?}", result.stop_reason);
    println!("Результат        : {:?}", result.outcome);
    println!("Позиций          : {}", result.samples_added);
    println!("Записей политики : {}", result.policy_targets_added);
    println!("Поисков MCTS     : {}", result.stats.searches);
    println!("Симуляций MCTS   : {}", result.stats.simulations);
    println!("Посещений рёбер  : {}", result.stats.root_edge_visits);
    println!("Кэш NN попад./пром.: {}/{}", result.stats.eval_cache_hits, result.stats.eval_cache_misses);
    println!("Время            : {:.6} с", elapsed.as_secs_f64());
    if result.plies != 0 {
        println!("Время/ход        : {:.3} мс", elapsed.as_secs_f64() * 1000.0 / result.plies as f64);
    }
}
