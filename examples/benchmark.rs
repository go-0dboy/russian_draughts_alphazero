use std::hint::black_box;
use std::time::Instant;

use russian_draughts_engine::{
    apply_move, generate_moves, Move, Position, DEFAULT_MOVE_BUFFER_CAPACITY,
};

const CORPUS: usize = 256;

#[inline(always)]
fn xorshift32(x: &mut u32) -> u32 {
    *x ^= *x << 13;
    *x ^= *x >> 17;
    *x ^= *x << 5;
    *x
}

fn build_position_corpus() -> [Position; CORPUS] {
    let mut corpus = [Position::initial(); CORPUS];
    let mut pos = Position::initial();
    let mut rng = 0x9E37_79B9u32;
    let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];

    let mut i = 0usize;
    while i < CORPUS {
        corpus[i] = pos;
        let len = generate_moves(pos, &mut moves);
        if len == 0 {
            pos = Position::initial();
        } else {
            let idx = (xorshift32(&mut rng) as usize) % len;
            pos = apply_move(pos, moves[idx]);
        }
        i += 1;
    }
    corpus
}

fn build_move_corpus(
    positions: &[Position; CORPUS],
) -> ([[Move; DEFAULT_MOVE_BUFFER_CAPACITY]; CORPUS], [u16; CORPUS], u64) {
    let mut all = [[Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY]; CORPUS];
    let mut counts = [0u16; CORPUS];
    let mut total = 0u64;

    let mut i = 0usize;
    while i < CORPUS {
        let len = generate_moves(positions[i], &mut all[i]);
        counts[i] = len as u16;
        total += len as u64;
        i += 1;
    }

    (all, counts, total)
}

fn bench_generate(positions: &[Position; CORPUS], rounds: u32) {
    let mut out = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut checksum = 0u64;
    let mut generated_moves = 0u64;

    let start = Instant::now();
    let mut r = 0u32;
    while r < rounds {
        let mut i = 0usize;
        while i < CORPUS {
            let pos = black_box(positions[i]);
            let len = generate_moves(pos, &mut out);
            generated_moves = generated_moves.wrapping_add(len as u64);
            if len != 0 {
                checksum ^= out[(i + r as usize) % len].raw();
            }
            i += 1;
        }
        r += 1;
    }
    black_box(checksum);

    let secs = start.elapsed().as_secs_f64();
    let calls = rounds as u64 * CORPUS as u64;
    println!("только генерация ходов");
    println!("  вызовов          : {calls}");
    println!("  ходов             : {generated_moves}");
    println!("  время             : {secs:.6} с");
    println!("  вызовов/с         : {:.0}", calls as f64 / secs);
    println!("  ходов/с           : {:.0}", generated_moves as f64 / secs);
}

#[inline(always)]
fn cached_metadata(m: Move) -> u64 {
    (m.from_to_key() as u64)
        ^ ((m.capture_count() as u64) << 10)
        ^ ((m.captured_kings_count() as u64) << 14)
        ^ ((m.is_capture() as u64) << 18)
        ^ ((m.moving_is_king() as u64) << 19)
        ^ ((m.ends_as_king() as u64) << 20)
        ^ ((m.promotes() as u64) << 21)
        ^ ((m.order_key() as u64) << 22)
}

#[inline(always)]
fn recomputed_metadata(pos: Position, m: Move) -> u64 {
    let captures = m.captures();
    let capture_count = captures.count_ones() as u8;
    let captured_kings_count = (captures & pos.kings).count_ones() as u8;
    let is_capture = captures != 0;
    let moving_is_king = (pos.kings & (1u32 << m.from())) != 0;
    let promotes = m.promotes();
    let ends_as_king = moving_is_king || promotes;
    let from_to_key = ((m.from() as u16) << 5) | m.to() as u16;
    let order_key = ((is_capture as u16) << 9)
        | ((capture_count as u16) << 5)
        | ((captured_kings_count as u16) << 1)
        | promotes as u16;

    (from_to_key as u64)
        ^ ((capture_count as u64) << 10)
        ^ ((captured_kings_count as u64) << 14)
        ^ ((is_capture as u64) << 18)
        ^ ((moving_is_king as u64) << 19)
        ^ ((ends_as_king as u64) << 20)
        ^ ((promotes as u64) << 21)
        ^ ((order_key as u64) << 22)
}

fn bench_metadata(
    positions: &[Position; CORPUS],
    move_sets: &[[Move; DEFAULT_MOVE_BUFFER_CAPACITY]; CORPUS],
    counts: &[u16; CORPUS],
    moves_per_round: u64,
    rounds: u32,
) {
    let total_visits = moves_per_round * rounds as u64;

    let mut cached_sum = 0u64;
    let start = Instant::now();
    let mut r = 0u32;
    while r < rounds {
        let mut i = 0usize;
        while i < CORPUS {
            let len = counts[i] as usize;
            let mut j = 0usize;
            while j < len {
                cached_sum = cached_sum.wrapping_add(cached_metadata(black_box(move_sets[i][j])));
                j += 1;
            }
            i += 1;
        }
        r += 1;
    }
    black_box(cached_sum);
    let cached_secs = start.elapsed().as_secs_f64();

    let mut recomputed_sum = 0u64;
    let start = Instant::now();
    let mut r = 0u32;
    while r < rounds {
        let mut i = 0usize;
        while i < CORPUS {
            let pos = black_box(positions[i]);
            let len = counts[i] as usize;
            let mut j = 0usize;
            while j < len {
                recomputed_sum = recomputed_sum
                    .wrapping_add(recomputed_metadata(pos, black_box(move_sets[i][j])));
                j += 1;
            }
            i += 1;
        }
        r += 1;
    }
    black_box(recomputed_sum);
    let recomputed_secs = start.elapsed().as_secs_f64();

    // The two paths must expose exactly the same semantics.
    assert_eq!(cached_sum, recomputed_sum);

    println!("метаданные A/B ({total_visits} обращений к ходам)");
    println!(
        "  кэшированные    : {:.6} с, {:.1} нс/ход",
        cached_secs,
        cached_secs * 1e9 / total_visits as f64
    );
    println!(
        "  пересчитанные   : {:.6} с, {:.1} нс/ход",
        recomputed_secs,
        recomputed_secs * 1e9 / total_visits as f64
    );
    println!("  ускорение         : {:.3}x", recomputed_secs / cached_secs);
}

fn bench_generate_consume_apply(positions: &[Position; CORPUS], rounds: u32) {
    let mut out = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut checksum = 0u64;
    let mut move_visits = 0u64;

    let start = Instant::now();
    let mut r = 0u32;
    while r < rounds {
        let mut i = 0usize;
        while i < CORPUS {
            let pos = black_box(positions[i]);
            let len = generate_moves(pos, &mut out);
            let mut j = 0usize;
            while j < len {
                let m = out[j];
                checksum = checksum.wrapping_add(cached_metadata(m));
                let child = apply_move(pos, m);
                checksum ^= (child.white as u64)
                    ^ ((child.black as u64) << 17)
                    ^ ((child.kings as u64) << 31);
                move_visits += 1;
                j += 1;
            }
            i += 1;
        }
        r += 1;
    }
    black_box(checksum);

    let secs = start.elapsed().as_secs_f64();
    println!("генерация + кэшированные метаданные + применение");
    println!("  ходов             : {move_visits}");
    println!("  время             : {secs:.6} с");
    println!("  ходов/с           : {:.0}", move_visits as f64 / secs);
}

fn main() {
    let rounds = std::env::args()
        .nth(1)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(2_000);
    println!("Бенчмарк горячего пути русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("позиций в корпусе : {CORPUS}");
    println!("раундов           : {rounds}");

    let positions = build_position_corpus();
    let (move_sets, counts, moves_per_round) = build_move_corpus(&positions);
    println!("ходов/корпус      : {moves_per_round}");

    bench_generate(&positions, rounds);
    bench_metadata(
        &positions,
        &move_sets,
        &counts,
        moves_per_round,
        rounds,
    );
    bench_generate_consume_apply(&positions, rounds);
}
