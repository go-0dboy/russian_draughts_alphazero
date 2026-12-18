use std::fs::File;
use std::io::{self, BufRead};
use russian_draughts_engine::{generate_moves, GameStatus, GameResult, Side, SearchDecision, endgame::RoadArbiter};

use russian_draughts_engine::{
    load_model, BatchEvaluationRequest, BatchSearchWorkspace, CpuNetwork, EvalBucket, Game,
    MctsConfig, MctsEdge, MctsEngine, MctsNode, MctsScratch, Move,
    PendingEvaluation, TtBucket, Wdl, DEFAULT_MOVE_BUFFER_CAPACITY, INVALID_EDGE, INVALID_NODE,
    MAX_SEARCH_DEPTH, NN_WEIGHT_COUNT,
};

const BATCH: usize = 8;

fn main() {
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/bootstrap_a2_v1.rdnn".to_string());
    let simulations: u32 = std::env::args().nth(2).unwrap().parse().unwrap();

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

    let batch = std::env::args().nth(3).map(|s| s.parse::<usize>().unwrap()).unwrap_or(BATCH);
    assert!((1..=BATCH).contains(&batch));
    let mut requests = [BatchEvaluationRequest::EMPTY; BATCH];
    let mut wdls = [Wdl::DRAW; BATCH];
    let mut pending = [PendingEvaluation::EMPTY; BATCH];
    let mut batch_moves = [Move::EMPTY; BATCH * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut batch_priors = [0.0f32; BATCH * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut path_nodes = [INVALID_NODE; BATCH * (MAX_SEARCH_DEPTH + 1)];
    let mut path_edges = [INVALID_EDGE; BATCH * MAX_SEARCH_DEPTH];
    let mut workspace = BatchSearchWorkspace::new(
        &mut requests[..batch],
        &mut wdls,
        &mut pending,
        &mut batch_moves,
        &mut batch_priors,
        &mut path_nodes,
        &mut path_edges,
    )
    .expect("invalid workspace");

    let mut game = Game::initial();
    assert!((2..=2048).contains(&simulations));
    let mut arbiter = RoadArbiter::default();
    println!("ready nn-bench/1");
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
        let n = generate_moves(game.position(), &mut moves);
        let status = match game.status_with_legal_count(n) {
            GameStatus::Finished(GameResult::Win(Side::White)) => "white",
            GameStatus::Finished(GameResult::Win(Side::Black)) => "black",
            GameStatus::Finished(GameResult::Draw(_)) => "draw",
            GameStatus::NeedsAdjudication(_) => "unknown",
            _ => "live",
        };
        match line.as_str() {
            "new" => {
                game = Game::initial();
                engine.reset();
                println!("ok");
            }
            "status" => println!("{status}"),
            "quit" => break,
            _ if status != "live" => println!("error finished"),
            "legal" => println!("moves {}", moves[..n].iter().copied().map(spec).collect::<Vec<_>>().join(" ")),
            "claim" if game.threefold_claim_available() => println!("ok"),
            "go" | "profile" => {
                engine.reset_search_graph();
                let result = engine.search_batched(&mut game, &mut evaluator, &mut arbiter,
                    simulations, &mut workspace).expect("benchmark search failed");
                assert_eq!(result.stop_reason, None, "incomplete benchmark search");
                assert_eq!(result.stats.simulations, simulations);
                if line == "profile" {
                    let mut visits = Vec::new();
                    for index in 0..engine.node(result.root).edge_count as usize {
                        let edge = engine.root_edge(result.root, index).unwrap();
                        let name = if edge.is_current_position_draw_claim() {
                            "claim".to_owned()
                        } else if edge.is_pre_move_draw_claim() {
                            format!("claim_move:{}", spec(edge.mv))
                        } else {
                            spec(edge.mv)
                        };
                        visits.push(format!("{name}={}", edge.visits));
                    }
                    let best = match result.decision {
                        SearchDecision::Move(m) => spec(m),
                        SearchDecision::ClaimDraw => "claim".to_owned(),
                        SearchDecision::ClaimDrawByMove(m) => format!("claim_move:{}", spec(m)),
                        _ => panic!("unexpected terminal"),
                    };
                    println!("profile {best} {} {}", result.root_value, visits.join(" "));
                    continue;
                }
                match result.decision {
                    SearchDecision::Move(m) => println!("bestmove {}", spec(m)),
                    SearchDecision::ClaimDraw => println!("claim"),
                    SearchDecision::ClaimDrawByMove(m) => println!("claim_move {}", spec(m)),
                    _ => println!("error unexpected terminal"),
                }
            }
            _ => {
                let (cmd, arg) = line.split_once(' ').unwrap_or(("", ""));
                match moves[..n].iter().copied().find(|m| spec(*m) == arg) {
                    Some(m) if cmd == "play" => {
                        game.play(m);
                        println!("ok");
                    }
                    Some(m) if cmd == "claim_move" && game.move_creates_third_repetition(m) => println!("ok"),
                    _ => println!("error illegal"),
                }
            }
        }
    }
}

fn spec(m: Move) -> String {
    let captured = (0..32).filter(|i| m.captures() & (1u32 << *i) != 0)
        .map(|i| (i + 1).to_string()).collect::<Vec<_>>().join(",");
    format!("{}:{}:{}", m.from() + 1, m.to() + 1, if captured.is_empty() { "-" } else { &captured })
}
