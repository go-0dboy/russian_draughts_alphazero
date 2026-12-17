use std::time::Instant;

use russian_draughts_engine::{
    run_self_play, EvalBucket, Game, MctsConfig, MctsEdge, MctsEngine, MctsNode, MctsScratch,
    NoAdjudicator, PolicyTarget, SelfPlayBuffer, SelfPlayConfig, TrainingSample, TtBucket,
    UniformEvaluator,
};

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

    let mut samples = [TrainingSample::EMPTY; 64];
    let mut targets = [PolicyTarget::EMPTY; 4096];
    let mut buffer = SelfPlayBuffer::new(&mut samples, &mut targets);
    let mut game = Game::initial();
    let mut evaluator = UniformEvaluator;
    let mut adjudicator = NoAdjudicator;

    let started = Instant::now();
    let result = run_self_play(
        &mut engine,
        &mut game,
        &mut evaluator,
        &mut adjudicator,
        &mut buffer,
        SelfPlayConfig {
            simulations_per_move: simulations,
            max_plies,
            ..SelfPlayConfig::default()
        },
    )
    .expect("self-play failed");
    let elapsed = started.elapsed();
    println!("Проверка self-play русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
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
