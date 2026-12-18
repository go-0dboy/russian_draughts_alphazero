//! Cross-language losslessness fixture. No weights or GPU required.
use russian_draughts_engine::{encode_state, generate_moves, EvaluationState, Game,
    Move, Position, Side, DEFAULT_MOVE_BUFFER_CAPACITY, NN_CELLS, NN_INPUT_PLANES};
use russian_draughts_engine::nn::{encode_compact_state, COMPACT_STATE_BYTES};
use std::io::{self, Write};

fn main() -> io::Result<()> {
    let mut game = Game::initial();
    let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut states = Vec::new();
    for i in 0..96 {
        // Vary history lengths, colors, promotions, mask boundaries, counters.
        if i % 16 == 0 { game = Game::initial(); }
        if i == 16 || i == 48 {
            game = Game::new(Position { white: 1 | (1 << 10), black: (1 << 31) | (1 << 20),
                kings: 1 | (1 << 31), side_to_move: if i == 16 { Side::White } else { Side::Black } });
        }
        let mut state = EvaluationState::from_game(&game);
        // Exercise both exact and saturated scalar values, independently of
        // the actual rules counters produced by the short fixture games.
        state.current_repetitions = (i % 5) as u8;
        state.reversible_len = (i * 3) as u16;
        state.material_unchanged_plies = i as u8;
        state.king_only_plies = (i % 40) as u8;
        state.three_vs_one_moves = (i % 20) as u8;
        state.big_road_chase_moves = (i % 8) as u8;
        state.three_vs_one_side = (i % 3) as u8;
        state.big_road_chaser = ((i / 3) % 3) as u8;
        states.push(state);
        let count = generate_moves(game.position(), &mut moves);
        if count == 0 { game = Game::initial(); }
        else { game.play(moves[(i * 7 + 3) % count]); }
    }
    states.push(EvaluationState::EMPTY);
    let mut out = io::BufWriter::new(io::stdout().lock());
    out.write_all(&(states.len() as u32).to_le_bytes())?;
    for state in states {
        let mut dense = [0f32; NN_INPUT_PLANES * NN_CELLS];
        let mut compact = [0u8; COMPACT_STATE_BYTES];
        encode_state(&state, &mut dense);
        encode_compact_state(&state, &mut compact);
        out.write_all(&compact)?;
        for value in dense { out.write_all(&value.to_le_bytes())?; }
    }
    out.flush()
}
