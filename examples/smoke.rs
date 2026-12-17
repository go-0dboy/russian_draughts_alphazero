use russian_draughts_engine::{generate_moves, Move, Position, DEFAULT_MOVE_BUFFER_CAPACITY};

fn main() {
    println!("Проверка генератора ходов русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    let pos = Position::initial();
    let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let len = generate_moves(pos, &mut moves);

    println!("Легальных ходов из начальной позиции: {len}");
    for mv in &moves[..len] {
        println!(
            "raw={:#018x} from={} to={} captures={:#010x}",
            mv.raw(),
            mv.from(),
            mv.to(),
            mv.captures()
        );
    }
}
