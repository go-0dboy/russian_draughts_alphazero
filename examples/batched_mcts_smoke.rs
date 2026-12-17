use std::time::Instant;

use russian_draughts_engine::{
    BatchEvaluationRequest, BatchSearchWorkspace, EvalBucket, Game, MctsConfig, MctsEdge,
    MctsEngine, MctsNode, MctsScratch, Move, NoAdjudicator, PendingEvaluation, TtBucket,
    UniformBatchEvaluator, Wdl, DEFAULT_MOVE_BUFFER_CAPACITY, INVALID_EDGE, INVALID_NODE,
    MAX_SEARCH_DEPTH,
};

const NODES: usize = 2048;
const EDGES: usize = 16384;
const TT_BUCKETS: usize = 512;
const EVAL_BUCKETS: usize = 256;
const POLICY_VALUES: usize = 32768;
const BATCH: usize = 8;

fn main() {
    let simulations: u32 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);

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
    .expect("invalid batch workspace");

    let mut game = Game::initial();
    let root_key = game.search_key();
    let mut evaluator = UniformBatchEvaluator;
    let mut adjudicator = NoAdjudicator;
    let started = Instant::now();
    let result = engine
        .search_batched(
            &mut game,
            &mut evaluator,
            &mut adjudicator,
            simulations,
            &mut workspace,
        )
        .expect("batched MCTS failed");
    let seconds = started.elapsed().as_secs_f64();
    println!("Проверка пакетного PUCT/MCTS русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("Ёмкость пакета      : {BATCH}");
    println!("Симуляций         : {}", result.stats.simulations);
    println!("Время             : {:.6} с", seconds);
    if seconds > 0.0 {
        println!("Симуляций/с       : {:.0}", result.stats.simulations as f64 / seconds);
    }
    println!("Пакетов NN         : {}", result.stats.nn_batches);
    println!("NN-оценок         : {}", result.stats.nn_evaluations);
    if result.stats.nn_batches != 0 {
        println!(
            "Средний NN batch : {:.2}",
            result.stats.nn_evaluations as f64 / result.stats.nn_batches as f64
        );
    }
    println!("Остановок пакета   : {}", result.stats.batch_stalls);
    println!("Кэш NN попад./пром.: {}/{}", result.stats.eval_cache_hits, result.stats.eval_cache_misses);
    println!("TT попад./пром.   : {}/{}", result.stats.tt_hits, result.stats.tt_misses);
    println!("Узлов/рёбер       : {}/{}", engine.node_len(), engine.edge_len());
    println!("Посещений корня   : {}", engine.node(result.root).visits);
    println!("Причина остановки : {:?}", result.stop_reason);

    assert_eq!(game.search_key(), root_key, "batched search must restore Game exactly");
}
