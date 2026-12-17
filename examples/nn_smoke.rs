use std::fs::File;

use russian_draughts_engine::{
    generate_moves, load_model, BatchEvaluationRequest, BatchEvaluator, CpuNetwork, EvaluationState,
    Game, Move, Wdl, NN_WEIGHT_COUNT, DEFAULT_MOVE_BUFFER_CAPACITY,
};

fn main() {
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/bootstrap_a2_v1.rdnn".to_string());
    let mut file = File::open(&model_path).expect("cannot open model");
    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = load_model(&mut file, &mut weights).expect("invalid model file");
    let mut network = CpuNetwork::new(&weights, header).expect("cannot construct CPU network");

    let game = Game::initial();
    let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let count = generate_moves(game.position(), &mut moves);
    let requests = [BatchEvaluationRequest {
        state: EvaluationState::from_game(&game),
        move_offset: 0,
        move_count: count as u16,
        _reserved: 0,
    }];
    let mut priors = [0.0f32; DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut wdls = [Wdl::DRAW; 1];
    network
        .evaluate_batch(&requests, &moves[..count], &mut priors[..count], &mut wdls)
        .expect("NN evaluation failed");
    println!("Проверка реальной NN русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("Семейство/версия модели : {:#018x}/{}", header.model_family, header.model_version);
    println!("Весов                    : {}", NN_WEIGHT_COUNT);
    println!("Вычислительный модуль    : {}", network.backend_name());
    println!("Легальных ходов          : {count}");
    println!("W/D/L                    : {:.6} {:.6} {:.6}", wdls[0].win, wdls[0].draw, wdls[0].loss);
    let mut i = 0usize;
    while i < count {
        println!(
            "{:02}: raw={:#018x} from={} to={} prior={:.6}",
            i,
            moves[i].raw(),
            moves[i].from(),
            moves[i].to(),
            priors[i]
        );
        i += 1;
    }
}
