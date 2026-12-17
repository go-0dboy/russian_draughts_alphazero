use russian_draughts_engine::{
    generate_moves, EvalBucket, EvaluationCache, EvaluationPayload, Game, InsertResult, Move,
    PolicyArena, Position, PositionKey, SearchKey, TranspositionTable, TtBucket, ZobristHash,
    DEFAULT_MOVE_BUFFER_CAPACITY,
};

#[test]
fn search_key_includes_ordered_network_context_in_56_bytes() {
    assert_eq!(core::mem::size_of::<SearchKey>(), 56);
}

#[test]
fn incremental_zobrist_matches_full_recomputation() {
    let mut game = Game::initial();
    let mut rng = 0xA5A5_5A5A_D3C1_B7E9u64;

    for _ in 0..256 {
        assert_eq!(game.zobrist(), ZobristHash::from_position(game.position()));

        let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
        let len = generate_moves(game.position(), &mut moves);
        if len == 0 {
            game = Game::initial();
            continue;
        }

        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let mv = moves[(rng as usize) % len];
        game.play(mv);

        assert_eq!(game.zobrist(), ZobristHash::from_position(game.position()));
    }
}

#[test]
fn zobrist_is_side_sensitive() {
    let p = Position::initial();
    let mut q = p;
    q.side_to_move = q.side_to_move.opposite();
    assert_ne!(ZobristHash::from_position(p), ZobristHash::from_position(q));
}

#[test]
fn search_key_keeps_exact_position_identity() {
    let game = Game::initial();
    let key = game.search_key();
    assert_eq!(key.position_key(), PositionKey::from_position(game.position()));
}

#[test]
fn repetition_history_changes_search_identity() {
    use russian_draughts_engine::{square, Side};

    fn s(name: &str) -> u8 {
        let b = name.as_bytes();
        square(b[0] - b'a', b[1] - b'1').unwrap()
    }
    fn bit(name: &str) -> u32 {
        1u32 << s(name)
    }
    fn find(game: &Game, from: &str, to: &str) -> Move {
        let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
        let len = generate_moves(game.position(), &mut moves);
        moves[..len]
            .iter()
            .copied()
            .find(|m| m.from() == s(from) && m.to() == s(to))
            .unwrap()
    }

    let p = Position {
        white: bit("a1"),
        black: bit("c1"),
        kings: bit("a1") | bit("c1"),
        side_to_move: Side::White,
    };
    let g0 = Game::new(p);
    let mut g1 = g0.clone();
    g1.play(find(&g1, "a1", "c3"));
    g1.play(find(&g1, "c1", "e3"));
    g1.play(find(&g1, "c3", "a1"));
    g1.play(find(&g1, "e3", "c1"));

    assert_eq!(g0.position(), g1.position());
    assert_ne!(g0.history().repetition_context(), g1.history().repetition_context());
    assert_ne!(g0.search_key(), g1.search_key());
}

#[test]
fn ordered_recent_history_changes_search_identity_even_when_board_and_rule_context_match() {
    use russian_draughts_engine::square;

    fn sq(name: &str) -> u8 {
        let b = name.as_bytes();
        square(b[0] - b'a', b[1] - b'1').unwrap()
    }
    fn play(game: &mut Game, from: &str, to: &str) {
        let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
        let len = generate_moves(game.position(), &mut moves);
        let mv = moves[..len]
            .iter()
            .copied()
            .find(|m| m.from() == sq(from) && m.to() == sq(to))
            .expect("fixture move must be legal");
        game.play(mv);
    }

    let mut a = Game::initial();
    play(&mut a, "a3", "b4");
    play(&mut a, "h6", "g5");
    play(&mut a, "c3", "d4");

    let mut b = Game::initial();
    play(&mut b, "c3", "d4");
    play(&mut b, "h6", "g5");
    play(&mut b, "a3", "b4");

    assert_eq!(a.position(), b.position());
    assert_eq!(a.history().repetition_context(), b.history().repetition_context());
    assert_eq!(a.packed_rule_state(), b.packed_rule_state());
    assert_ne!(a.network_context(), b.network_context());
    assert_ne!(a.search_key(), b.search_key());
    assert_ne!(a.search_hash(), b.search_hash());
}

fn key(n: u64) -> SearchKey {
    SearchKey::new(
        PositionKey(((n as u128) << 64) | (n.wrapping_mul(17) as u128)),
        ((n.wrapping_mul(31) as u128) << 64) | n.wrapping_mul(47) as u128,
        ((n.wrapping_mul(53) as u128) << 64) | n.wrapping_mul(71) as u128,
        n.wrapping_mul(97),
    )
}

#[test]
fn tt_verifies_full_key_not_only_hash() {
    let mut backing = [TtBucket::EMPTY; 1];
    let mut tt = TranspositionTable::new(&mut backing);
    let h = 0x1234_5678_9ABC_DEF0;
    assert_eq!(tt.insert(h, key(1), 42, 10), InsertResult::InsertedEmpty);
    assert_eq!(tt.find(h, key(1)), Some(42));
    assert_eq!(tt.find(h, key(2)), None);
}

#[test]
fn tt_is_four_way_and_replaces_lowest_priority_in_same_generation() {
    let mut backing = [TtBucket::EMPTY; 1];
    let mut tt = TranspositionTable::new(&mut backing);

    tt.insert(0x10, key(1), 1, 100);
    tt.insert(0x20, key(2), 2, 200);
    tt.insert(0x30, key(3), 3, 50);
    tt.insert(0x40, key(4), 4, 300);

    assert_eq!(tt.insert(0x50, key(5), 5, 500), InsertResult::Replaced);
    assert_eq!(tt.find(0x30, key(3)), None);
    assert_eq!(tt.find(0x10, key(1)), Some(1));
    assert_eq!(tt.find(0x20, key(2)), Some(2));
    assert_eq!(tt.find(0x40, key(4)), Some(4));
    assert_eq!(tt.find(0x50, key(5)), Some(5));
}

#[test]
fn tt_generation_lazily_invalidates_previous_graph() {
    let mut backing = [TtBucket::EMPTY; 1];
    let mut tt = TranspositionTable::new(&mut backing);
    tt.insert(0x10, key(1), 1, 100);
    tt.insert(0x20, key(2), 2, 200);
    assert_eq!(tt.find(0x10, key(1)), Some(1));
    assert_eq!(tt.find(0x20, key(2)), Some(2));

    tt.next_generation();
    // Old NodeIds point into the cleared MCTS arena and must become invisible
    // without physically clearing the backing bucket.
    assert_eq!(tt.find(0x10, key(1)), None);
    assert_eq!(tt.find(0x20, key(2)), None);

    // A stale way is reusable immediately and then belongs to the new graph.
    assert_eq!(tt.insert(0x30, key(3), 3, 50), InsertResult::InsertedEmpty);
    assert_eq!(tt.find(0x30, key(3)), Some(3));
    assert_eq!(tt.find(0x10, key(1)), None);
}

#[test]
fn fixed_evaluation_cache_round_trips_wdl_and_policy_handle() {
    let mut backing = [EvalBucket::EMPTY; 2];
    let mut cache = EvaluationCache::new(&mut backing);
    let k = key(77);
    let h = 0x7777;
    let eval = EvaluationPayload {
        win: 0.25,
        draw: 0.50,
        loss: 0.25,
        policy_slot: 123,
    };

    assert_eq!(cache.insert(h, k, eval), InsertResult::InsertedEmpty);
    assert_eq!(cache.find(h, k), Some(eval));
    assert_eq!(cache.find(h, key(78)), None);
}

#[test]
fn tt_layout_stays_compact() {
    use russian_draughts_engine::tt::EvalEntry;
    use russian_draughts_engine::{TtEntry, TtBucket, EvaluationPayload};
    assert_eq!(core::mem::size_of::<TtEntry>(), 72);
    assert_eq!(core::mem::size_of::<TtBucket>(), 288);
    assert_eq!(core::mem::size_of::<EvaluationPayload>(), 16);
    assert_eq!(core::mem::size_of::<EvalEntry>(), 88);
    assert_eq!(core::mem::size_of::<EvalBucket>(), 352);
}


#[test]
fn fixed_policy_arena_packs_offset_and_move_count_into_u32_handle() {
    let mut values = [0.0f32; 32];
    let mut arena = PolicyArena::new(&mut values);
    let priors = [0.1f32, 0.2, 0.3, 0.4];
    let handle = arena.alloc_copy(&priors).unwrap();
    let payload = EvaluationPayload {
        win: 0.2,
        draw: 0.6,
        loss: 0.2,
        policy_slot: handle,
    };
    assert_eq!(payload.policy_start(), Some(0));
    assert_eq!(payload.policy_len(), 4);
    assert_eq!(arena.get(handle), Some(&priors[..]));
}
