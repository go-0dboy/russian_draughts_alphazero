use std::hint::black_box;
use std::time::Instant;

use russian_draughts_engine::{
    generate_moves, Game, Move, PositionKey, SearchKey, TranspositionTable, TtBucket, ZobristHash,
    DEFAULT_MOVE_BUFFER_CAPACITY,
};

const TT_BUCKETS: usize = 1024;
const SPREAD_KEYS: usize = 256;

fn main() {
    let rounds: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1_000_000);

    let game = Game::initial();
    let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let len = generate_moves(game.position(), &mut moves);
    let mv = moves[0];

    let start = Instant::now();
    let parent_hash = game.zobrist();
    let mut i = 0usize;
    while i < rounds {
        let next = parent_hash.after_move(black_box(game.position()), black_box(mv));
        black_box(next);
        i += 1;
    }
    let incremental = start.elapsed();

    let child = russian_draughts_engine::apply_move(game.position(), mv);
    let start = Instant::now();
    let mut full = ZobristHash::default();
    i = 0;
    while i < rounds {
        full = black_box(ZobristHash::from_position(black_box(child)));
        i += 1;
    }
    black_box(full);
    let recompute = start.elapsed();

    let mut buckets = [TtBucket::EMPTY; TT_BUCKETS];
    let mut tt = TranspositionTable::new(&mut buckets);
    let hot_key = game.search_key();
    let hot_hash = game.search_hash();
    tt.insert(hot_hash, hot_key, 123, 100);

    let start = Instant::now();
    let mut sum = 0u64;
    i = 0;
    while i < rounds {
        sum = sum.wrapping_add(
            black_box(tt.find(black_box(hot_hash), black_box(hot_key)).unwrap()) as u64,
        );
        i += 1;
    }
    black_box(sum);
    let hot_hits = start.elapsed();

    // Spread probes across 256 distinct buckets instead of benchmarking only one
    // permanently hot cache line. The odd multiplier permutes low bucket bits.
    let mut hashes = [0u64; SPREAD_KEYS];
    let mut keys = [SearchKey::EMPTY; SPREAD_KEYS];
    i = 0;
    while i < SPREAD_KEYS {
        let n = i as u64 + 1;
        let hash = n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let key = SearchKey::new(
            PositionKey((n as u128) | ((n.wrapping_mul(17) as u128) << 64)),
            (n.wrapping_mul(31) as u128) | ((n.wrapping_mul(47) as u128) << 64),
            (n.wrapping_mul(53) as u128) | ((n.wrapping_mul(71) as u128) << 64),
            n.wrapping_mul(97),
        );
        hashes[i] = hash;
        keys[i] = key;
        tt.insert(hash, key, i as u32 + 1, 100);
        i += 1;
    }

    let start = Instant::now();
    sum = 0;
    i = 0;
    while i < rounds {
        let j = i & (SPREAD_KEYS - 1);
        let found = tt
            .find(black_box(hashes[j]), black_box(keys[j]))
            .expect("spread key unexpectedly evicted");
        sum = sum.wrapping_add(black_box(found) as u64);
        i += 1;
    }
    black_box(sum);
    let spread_hits = start.elapsed();

    let start = Instant::now();
    let mut misses = 0u64;
    i = 0;
    while i < rounds {
        let j = i & (SPREAD_KEYS - 1);
        // Same bucket address as a real entry, different exact SearchKey.
        let mut miss = keys[j];
        miss.rule_state ^= 0x8000_0000_0000_0000;
        misses += tt.find(black_box(hashes[j]), black_box(miss)).is_none() as u64;
        i += 1;
    }
    black_box(misses);
    let tt_misses = start.elapsed();
    println!("Бенчмарк хеширования/TT русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("Раундов                  : {rounds}");
    println!("Легальных ходов           : {len}");
    println!("Zobrist инкрементально     : {:.3} нс/операцию", incremental.as_secs_f64() * 1e9 / rounds as f64);
    println!("Zobrist полный пересчёт    : {:.3} нс/операцию", recompute.as_secs_f64() * 1e9 / rounds as f64);
    println!("TT попадание (горячее)     : {:.3} нс/операцию", hot_hits.as_secs_f64() * 1e9 / rounds as f64);
    println!("TT попадание (разнесённое) : {:.3} нс/операцию", spread_hits.as_secs_f64() * 1e9 / rounds as f64);
    println!("TT промах exact-key        : {:.3} нс/операцию", tt_misses.as_secs_f64() * 1e9 / rounds as f64);
}
