use std::time::Instant;

use russian_draughts_engine::{
    EvalBucket, Game, MctsConfig, MctsEdge, MctsEngine, MctsNode, MctsScratch,
    NoAdjudicator, SearchDecision, TtBucket, UniformEvaluator,
};

const NODES: usize = 512;
const EDGES: usize = 4096;
const TT_BUCKETS: usize = 256;
const EVAL_BUCKETS: usize = 128;
const POLICY_VALUES: usize = 8192;

fn main() {
    let simulations: u32 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);

    let mut nodes = [MctsNode::EMPTY; NODES];
    let mut edges = [MctsEdge::EMPTY; EDGES];
    let mut tt = [TtBucket::EMPTY; TT_BUCKETS];
    let mut eval = [EvalBucket::EMPTY; EVAL_BUCKETS];
    let mut policy = [0.0f32; POLICY_VALUES];
    let mut scratch = MctsScratch::new();

    let mut search = MctsEngine::new(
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

    let mut game = Game::initial();
    let root_key = game.search_key();
    let mut evaluator = UniformEvaluator;
    let mut adjudicator = NoAdjudicator;

    let started = Instant::now();
    let result = search
        .search(&mut game, &mut evaluator, &mut adjudicator, simulations)
        .expect("MCTS search failed");
    let elapsed = started.elapsed();
    let seconds = elapsed.as_secs_f64();
    println!("Проверка PUCT/MCTS русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("Симуляций        : {}", result.stats.simulations);
    println!("Время            : {:.6} с", seconds);
    if seconds > 0.0 {
        println!("Симуляций/с      : {:.0}", result.stats.simulations as f64 / seconds);
        println!("Расширений/с     : {:.0}", result.stats.expansions as f64 / seconds);
    }
    println!("Узлов            : {}", search.node_len());
    println!("Рёбер            : {}", search.edge_len());
    println!("Расширений       : {}", result.stats.expansions);
    println!("TT попадания/промахи : {}/{}", result.stats.tt_hits, result.stats.tt_misses);
    println!(
        "Кэш NN попад./пром.: {}/{}",
        result.stats.eval_cache_hits, result.stats.eval_cache_misses
    );
    println!("Циклов-ничьих    : {}", result.stats.cycle_draws);
    println!("Отсечений глубины: {}", result.stats.depth_cutoffs);
    println!("Отсечений истории: {}", result.stats.history_cutoffs);
    println!("Причина остановки: {:?}", result.stop_reason);
    println!("Посещений корня  : {}", search.node(result.root).visits);
    println!("Оценка корня     : {:.6}", result.root_value);
    match result.decision {
        SearchDecision::Move(mv) => println!(
            "Решение           : ход raw={:#018x}, from={}, to={}",
            mv.raw(),
            mv.from(),
            mv.to()
        ),
        SearchDecision::ClaimDraw => println!("Решение           : заявить ничью"),
        SearchDecision::ClaimDrawByMove(mv) => println!(
            "Решение           : заявить ничью объявленным ходом raw={:#018x}, from={}, to={}",
            mv.raw(), mv.from(), mv.to()
        ),
        SearchDecision::Terminal(outcome) => println!("Решение           : терминал {outcome:?}"),
    }

    assert_eq!(game.search_key(), root_key, "search must restore Game exactly");
}
