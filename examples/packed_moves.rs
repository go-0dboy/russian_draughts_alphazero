use russian_draughts_engine::{generate_moves, Move, Position, DEFAULT_MOVE_BUFFER_CAPACITY};

fn main() {
    println!("Проверка упаковки ходов русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    let pos = Position::initial();
    let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let len = generate_moves(pos, &mut moves);

    let mut i = 0usize;
    while i < len {
        let m = moves[i];
        println!(
            "{:02}: raw={:#018x} from={} to={} ft_key={} cap={} cap_k={} king={} end_king={} promo={} order={}",
            i,
            m.raw(),
            m.from(),
            m.to(),
            m.from_to_key(),
            m.capture_count(),
            m.captured_kings_count(),
            m.moving_is_king(),
            m.ends_as_king(),
            m.promotes(),
            m.order_key(),
        );
        i += 1;
    }
}
