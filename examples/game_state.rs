use russian_draughts_engine::{generate_moves, Game, Move, DEFAULT_MOVE_BUFFER_CAPACITY};

fn main() {
    println!("Проверка состояния партии русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    let mut game = Game::initial();
    let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let len = generate_moves(game.position(), &mut moves);

    println!("Начальный статус : {:?}", game.status());
    println!("Легальных ходов  : {len}");
    println!("Записей истории  : {}", game.history().len());

    if len != 0 {
        game.play(moves[0]);
        println!("После одного хода: {:?}", game.status());
        println!("Записей истории  : {}", game.history().len());
    }
}
