use russian_draughts_engine::{generate_moves, Move, Position, Side};

const LARGE_BUFFER: usize = 4096;

#[inline(always)]
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline]
fn trim_to_12(mut bb: u32) -> u32 {
    while bb.count_ones() > 12 {
        bb &= bb - 1;
    }
    bb
}

fn main() {
    let rounds: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1_000_000);

    let mut rng = 0xA1B2_C3D4_E5F6_1029u64;
    let mut out = [Move::EMPTY; LARGE_BUFFER];
    let mut max_count = 0usize;
    let mut max_pos = Position::initial();
    let mut over_256 = 0u64;
    let mut i = 0u64;

    while i < rounds {
        let white = trim_to_12(next_u64(&mut rng) as u32);
        let black = trim_to_12((next_u64(&mut rng) as u32) & !white);
        let occupied = white | black;
        let kings = (next_u64(&mut rng) as u32) & occupied;
        let side_to_move = if (next_u64(&mut rng) & 1) == 0 {
            Side::White
        } else {
            Side::Black
        };
        let pos = Position {
            white,
            black,
            kings,
            side_to_move,
        };

        let count = generate_moves(pos, &mut out);
        if count > max_count {
            max_count = count;
            max_pos = pos;
        }
        over_256 += (count > 256) as u64;
        i += 1;
    }
    println!("Стресс-тест числа ходов русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("Позиций     : {rounds}");
    println!("Макс. ходов : {max_count}");
    println!(">256 ходов   : {over_256}");
    println!("Белые       : 0x{:08x}", max_pos.white);
    println!("Чёрные      : 0x{:08x}", max_pos.black);
    println!("Дамки       : 0x{:08x}", max_pos.kings);
    println!("Ход стороны : {:?}", max_pos.side_to_move);
}
