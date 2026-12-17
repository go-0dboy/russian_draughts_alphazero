use std::fs::File;
use std::time::Instant;

use russian_draughts_engine::{
    load_model, BatchEvaluationRequest, BatchSearchWorkspace, CpuNetwork, EvalBucket, Game,
    MctsConfig, MctsEdge, MctsEngine, MctsNode, MctsScratch, Move, NoAdjudicator,
    PendingEvaluation, TtBucket, Wdl, DEFAULT_MOVE_BUFFER_CAPACITY, INVALID_EDGE, INVALID_NODE,
    MAX_SEARCH_DEPTH, NN_WEIGHT_COUNT,
};

const BATCH: usize = 8;

fn main() {
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/bootstrap_a2_v1.rdnn".to_string());
    let simulations: u32 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(64);

    let mut model_file = File::open(&model_path).expect("cannot open model");
    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let model = load_model(&mut model_file, &mut weights).expect("invalid model");
    let mut evaluator = CpuNetwork::new(&weights, model).expect("cannot construct CPU network");

    let mut nodes = [MctsNode::EMPTY; 4096];
    let mut edges = [MctsEdge::EMPTY; 32768];
    let mut tt = [TtBucket::EMPTY; 1024];
    let mut eval = [EvalBucket::EMPTY; 512];
    let mut policy_cache = [0.0f32; 65536];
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
    .expect("invalid workspace");

    let mut game = Game::initial();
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
        .expect("real-NN MCTS failed");
    let seconds = started.elapsed().as_secs_f64();
    println!("Проверка пакетного MCTS с реальной NN v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("Модель             : {model_path}");
    println!("Вычислитель NN     : {}", evaluator.backend_name());
    println!("Симуляций          : {}", result.stats.simulations);
    println!("Время              : {:.6} с", seconds);
    if seconds > 0.0 {
        println!("Симуляций/с        : {:.1}", result.stats.simulations as f64 / seconds);
    }
    println!("Пакеты NN/оценки   : {}/{}", result.stats.nn_batches, result.stats.nn_evaluations);
    if result.stats.nn_batches != 0 {
        println!("Средний пакет NN   : {:.2}", result.stats.nn_evaluations as f64 / result.stats.nn_batches as f64);
    }
    println!("TT попадания/промахи: {}/{}", result.stats.tt_hits, result.stats.tt_misses);
    println!("Кэш NN попад./пром.: {}/{}", result.stats.eval_cache_hits, result.stats.eval_cache_misses);
    println!("Оценка корня       : {:.6}", engine.node(result.root).mean_value());
    println!("Решение             : {:?}", result.decision);
}
