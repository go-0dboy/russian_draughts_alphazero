use std::fs::File;
use std::time::Instant;

use russian_draughts_engine::{
    load_model, run_self_play_batched, write_dataset, BatchEvaluationRequest, BatchSearchWorkspace,
    CpuNetwork, DatasetMetadata, EvalBucket, Game, MctsConfig, MctsEdge, MctsEngine, MctsNode,
    MctsScratch, Move, NoAdjudicator, PendingEvaluation, PolicyTarget, SelfPlayBuffer,
    SelfPlayConfig, TrainingSample, TtBucket, Wdl, DEFAULT_MOVE_BUFFER_CAPACITY, INVALID_EDGE,
    INVALID_NODE, MAX_SEARCH_DEPTH, NN_WEIGHT_COUNT,
};

const BATCH: usize = 8;

fn main() {
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/bootstrap_a2_v1.rdnn".to_string());
    let output_path = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "selfplay.rdz".to_string());
    let simulations: u32 = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(800);
    let max_plies: u16 = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(256);

    let mut model_file = File::open(&model_path).expect("cannot open model");
    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let model = load_model(&mut model_file, &mut weights).expect("invalid model");
    let mut evaluator = CpuNetwork::new(&weights, model).expect("cannot construct CPU network");

    let mut nodes = vec![MctsNode::EMPTY; 32768];
    let mut edges = vec![MctsEdge::EMPTY; 262144];
    let mut tt = vec![TtBucket::EMPTY; 16384];
    let mut eval = vec![EvalBucket::EMPTY; 8192];
    let mut policy_cache = vec![0.0f32; 524288];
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

    let mut samples = vec![TrainingSample::EMPTY; max_plies as usize + 1];
    let mut policies = vec![PolicyTarget::EMPTY; (max_plies as usize + 1) * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut buffer = SelfPlayBuffer::new(&mut samples, &mut policies);
    let mut game = Game::initial();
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
    .expect("NN self-play failed");

    let mut out = File::create(&output_path).expect("cannot create dataset");
    let header = write_dataset(
        &mut out,
        buffer.samples(),
        buffer.policies(),
        DatasetMetadata {
            model_family: model.model_family,
            model_version: model.model_version,
        },
    )
    .expect("dataset write failed");
    println!("Self-play и экспорт данных русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("Модель              : {model_path}");
    println!("Вычислитель NN      : {}", evaluator.backend_name());
    println!("Выходной файл       : {output_path}");
    println!("Симуляций/ход       : {simulations}");
    println!("Сыграно ходов       : {}", result.plies);
    println!("Остановка/результат : {:?} / {:?}", result.stop_reason, result.outcome);
    println!("Позиций/записей политики: {}/{}", header.sample_count, header.policy_count);
    println!("CRC32 данных        : {:08x}", header.payload_crc32);
    println!("Общее время         : {:.3} с", started.elapsed().as_secs_f64());
}
