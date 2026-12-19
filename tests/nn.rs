use russian_draughts_engine::{
    generate_moves,
    nn::{encode_state, CpuNetwork, ModelHeader, NN_CELLS, NN_INPUT_PLANES, NN_WEIGHT_COUNT},
    BatchEvaluationRequest, BatchEvaluator, EvaluationState, Game, Move, Wdl,
};


#[test]
fn current_network_architecture_has_expected_half_million_scale() {
    use russian_draughts_engine::{NN_ARCHITECTURE_ID, NN_CHANNELS, NN_POLICY_FEATURES, NN_RESIDUAL_BLOCKS};
    assert_eq!(NN_ARCHITECTURE_ID, 2);
    assert_eq!(NN_CHANNELS, 64);
    assert_eq!(NN_RESIDUAL_BLOCKS, 6);
    assert_eq!(NN_POLICY_FEATURES, 360);
    assert_eq!(NN_WEIGHT_COUNT, 494_340);
}

#[test]
fn expanded_bootstrap_detects_two_trailing_identity_residual_blocks() {
    use russian_draughts_engine::load_model;
    let bytes = include_bytes!("../models/bootstrap_a2_v1.rdnn");
    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = load_model(&mut &bytes[..], &mut weights).unwrap();
    let net = CpuNetwork::new(&weights, header).unwrap();
    assert_eq!(net.identity_residual_block_count(), 2);
    assert!(net.paired_output_compression_available());
    assert!(net.paired_output_compression_enabled());
}

#[test]
fn paired_output_compression_matches_full_expanded_trunk() {
    use russian_draughts_engine::{load_model, CpuBackendKind, NN_CPU_BATCH};
    let bytes = include_bytes!("../models/bootstrap_a2_v1.rdnn");
    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = load_model(&mut &bytes[..], &mut weights).unwrap();
    let mut full = CpuNetwork::new_with_backend(&weights, header, CpuBackendKind::Scalar).unwrap();
    assert!(full.paired_output_compression_available());
    full.set_paired_output_compression(false);
    let mut compressed = CpuNetwork::new_with_backend(&weights, header, CpuBackendKind::Scalar).unwrap();

    let mut game = Game::initial();
    let mut requests = [BatchEvaluationRequest::EMPTY; NN_CPU_BATCH];
    let mut flat_moves = [Move::EMPTY; NN_CPU_BATCH * 256];
    let mut move_len = 0usize;
    for lane in 0..NN_CPU_BATCH {
        let mut moves = [Move::EMPTY; 256];
        let n = generate_moves(game.position(), &mut moves);
        flat_moves[move_len..move_len + n].copy_from_slice(&moves[..n]);
        requests[lane] = BatchEvaluationRequest {
            state: EvaluationState::from_game(&game),
            move_offset: move_len as u32,
            move_count: n as u16,
            _reserved: 0,
        };
        move_len += n;
        game.play(moves[(lane * 3 + 1) % n]);
    }

    let mut p_full = [0.0f32; NN_CPU_BATCH * 256];
    let mut p_comp = [0.0f32; NN_CPU_BATCH * 256];
    let mut w_full = [Wdl::DRAW; NN_CPU_BATCH];
    let mut w_comp = [Wdl::DRAW; NN_CPU_BATCH];
    full.evaluate_batch(&requests, &flat_moves[..move_len], &mut p_full[..move_len], &mut w_full).unwrap();
    compressed.evaluate_batch(&requests, &flat_moves[..move_len], &mut p_comp[..move_len], &mut w_comp).unwrap();
    for i in 0..move_len {
        assert!((p_full[i] - p_comp[i]).abs() < 1.0e-7);
    }
    for i in 0..NN_CPU_BATCH {
        assert!((w_full[i].win - w_comp[i].win).abs() < 1.0e-7);
        assert!((w_full[i].draw - w_comp[i].draw).abs() < 1.0e-7);
        assert!((w_full[i].loss - w_comp[i].loss).abs() < 1.0e-7);
    }
}

#[test]
fn paired_output_compression_disables_when_symmetry_is_broken() {
    use russian_draughts_engine::{load_model, CpuBackendKind};
    let bytes = include_bytes!("../models/bootstrap_a2_v1.rdnn");
    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = load_model(&mut &bytes[..], &mut weights).unwrap();
    // The first two output channels of the stem are an exact expanded pair.
    // Perturbing one weight must force the general 64-channel path.
    weights[NN_INPUT_PLANES * 3 * 3] += 1.0e-3;
    let net = CpuNetwork::new_with_backend(&weights, header, CpuBackendKind::Scalar).unwrap();
    assert!(!net.paired_output_compression_available());
    assert!(!net.paired_output_compression_enabled());
}

#[test]
fn legacy_architecture_one_model_is_rejected_not_reinterpreted() {
    use russian_draughts_engine::{load_model, ModelError};
    let bytes = include_bytes!("../models/bootstrap_v1.rdnn");
    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let err = load_model(&mut &bytes[..], &mut weights).unwrap_err();
    assert_eq!(err, ModelError::ArchitectureMismatch);
}

#[test]
fn encoded_initial_state_has_expected_piece_and_board_planes() {
    let game = Game::initial();
    let state = EvaluationState::from_game(&game);
    let mut input = [0.0f32; NN_INPUT_PLANES * NN_CELLS];
    encode_state(&state, &mut input);
    let sum_plane = |plane: usize| -> f32 {
        input[plane * NN_CELLS..(plane + 1) * NN_CELLS].iter().copied().sum()
    };
    assert_eq!(sum_plane(0), 12.0); // self men
    assert_eq!(sum_plane(1), 0.0);  // self kings
    assert_eq!(sum_plane(2), 12.0); // opponent men
    assert_eq!(sum_plane(3), 0.0);
    assert_eq!(sum_plane(32), 32.0); // playable-square mask
}

#[test]
fn zero_weight_network_returns_uniform_wdl_and_legal_move_policy() {
    let weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = ModelHeader { architecture: russian_draughts_engine::Architecture::Small, model_family: 1, model_version: 1, weights_crc32: 0 };
    let mut net = CpuNetwork::new(&weights, header).unwrap();
    let game = Game::initial();
    let state = EvaluationState::from_game(&game);
    let mut moves = [Move::EMPTY; 256];
    let count = generate_moves(game.position(), &mut moves);
    let request = [BatchEvaluationRequest {
        state,
        move_offset: 0,
        move_count: count as u16,
        _reserved: 0,
    }];
    let mut priors = [0.0f32; 256];
    let mut wdls = [Wdl::DRAW; 1];
    net.evaluate_batch(&request, &moves[..count], &mut priors[..count], &mut wdls).unwrap();

    let third = 1.0f32 / 3.0;
    assert!((wdls[0].win - third).abs() < 1.0e-6);
    assert!((wdls[0].draw - third).abs() < 1.0e-6);
    assert!((wdls[0].loss - third).abs() < 1.0e-6);
    let expected = 1.0 / count as f32;
    for &p in &priors[..count] {
        assert!((p - expected).abs() < 1.0e-6);
    }
}

#[test]
fn bootstrap_binary_matches_pytorch_reference_on_initial_position() {
    use russian_draughts_engine::load_model;
    let bytes = include_bytes!("../models/bootstrap_a2_v1.rdnn");
    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = load_model(&mut &bytes[..], &mut weights).unwrap();
    let mut net = CpuNetwork::new(&weights, header).unwrap();
    let game = Game::initial();
    let state = EvaluationState::from_game(&game);
    let mut moves = [Move::EMPTY; 256];
    let count = generate_moves(game.position(), &mut moves);
    assert_eq!(count, 7);
    let request = [BatchEvaluationRequest {
        state,
        move_offset: 0,
        move_count: count as u16,
        _reserved: 0,
    }];
    let mut priors = [0.0f32; 256];
    let mut wdls = [Wdl::DRAW; 1];
    net.evaluate_batch(&request, &moves[..count], &mut priors[..count], &mut wdls).unwrap();

    let expected_wdl = [0.30051684f32, 0.36753142, 0.33195171];
    let got_wdl = [wdls[0].win, wdls[0].draw, wdls[0].loss];
    for i in 0..3 {
        assert!((got_wdl[i] - expected_wdl[i]).abs() < 2.0e-4, "wdl {i}: {} != {}", got_wdl[i], expected_wdl[i]);
    }
    let expected = [
        0.14327705f32,
        0.14190845,
        0.14196858,
        0.13924427,
        0.14306186,
        0.14708425,
        0.14345549,
    ];
    for i in 0..7 {
        assert!((priors[i] - expected[i]).abs() < 2.0e-4, "prior {i}: {} != {}", priors[i], expected[i]);
    }
}

#[test]
fn auto_cpu_backend_matches_scalar_reference_on_real_batch() {
    use russian_draughts_engine::{best_cpu_backend, CpuBackendKind, NN_CPU_BATCH};
    use russian_draughts_engine::load_model;

    let bytes = include_bytes!("../models/bootstrap_a2_v1.rdnn");
    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = load_model(&mut &bytes[..], &mut weights).unwrap();
    let mut scalar = CpuNetwork::new_with_backend(&weights, header, CpuBackendKind::Scalar).unwrap();
    scalar.set_paired_output_compression(false);
    let mut fast = CpuNetwork::new_with_backend(&weights, header, best_cpu_backend()).unwrap();

    let mut game = Game::initial();
    let mut requests = [BatchEvaluationRequest::EMPTY; NN_CPU_BATCH];
    let mut flat_moves = [Move::EMPTY; NN_CPU_BATCH * 256];
    let mut move_len = 0usize;
    for lane in 0..NN_CPU_BATCH {
        let mut moves = [Move::EMPTY; 256];
        let n = generate_moves(game.position(), &mut moves);
        assert!(n > 0);
        flat_moves[move_len..move_len + n].copy_from_slice(&moves[..n]);
        requests[lane] = BatchEvaluationRequest {
            state: EvaluationState::from_game(&game),
            move_offset: move_len as u32,
            move_count: n as u16,
            _reserved: 0,
        };
        move_len += n;
        game.play(moves[(lane * 3 + 1) % n]);
    }

    let mut scalar_priors = [0.0f32; NN_CPU_BATCH * 256];
    let mut fast_priors = [0.0f32; NN_CPU_BATCH * 256];
    let mut scalar_wdl = [Wdl::DRAW; NN_CPU_BATCH];
    let mut fast_wdl = [Wdl::DRAW; NN_CPU_BATCH];
    scalar.evaluate_batch(&requests, &flat_moves[..move_len], &mut scalar_priors[..move_len], &mut scalar_wdl).unwrap();
    fast.evaluate_batch(&requests, &flat_moves[..move_len], &mut fast_priors[..move_len], &mut fast_wdl).unwrap();

    for i in 0..move_len {
        assert!((scalar_priors[i] - fast_priors[i]).abs() < 5.0e-5,
            "prior {i}: scalar={} fast={}", scalar_priors[i], fast_priors[i]);
    }
    for i in 0..NN_CPU_BATCH {
        assert!((scalar_wdl[i].win - fast_wdl[i].win).abs() < 5.0e-5);
        assert!((scalar_wdl[i].draw - fast_wdl[i].draw).abs() < 5.0e-5);
        assert!((scalar_wdl[i].loss - fast_wdl[i].loss).abs() < 5.0e-5);
    }
}

#[test]
fn selected_cpu_backend_is_available() {
    use russian_draughts_engine::best_cpu_backend;
    assert!(best_cpu_backend().is_available());
}


#[test]
fn shared_inference_service_preserves_network_outputs_for_multiple_clients() {
    use std::sync::{Arc, Barrier};
    use std::thread;
    use russian_draughts_engine::{
        best_cpu_backend, SharedInferenceConfig, SharedInferenceHub, NN_CPU_BATCH,
    };

    let weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = ModelHeader { architecture: russian_draughts_engine::Architecture::Small, model_family: 7, model_version: 3, weights_crc32: 0 };
    let hub = SharedInferenceHub::spawn(
        weights,
        header,
        best_cpu_backend(),
        SharedInferenceConfig { coalesce_micros: 500 },
    ).unwrap();
    let barrier = Arc::new(Barrier::new(3));
    let c0 = hub.client(0).unwrap();
    let c1 = hub.client(1).unwrap();

    let worker = |mut client: russian_draughts_engine::SharedInferenceClient, barrier: Arc<Barrier>| {
        thread::spawn(move || {
            let game = Game::initial();
            let state = EvaluationState::from_game(&game);
            let mut moves = [Move::EMPTY; 256];
            let count = generate_moves(game.position(), &mut moves);
            let request = [BatchEvaluationRequest {
                state,
                move_offset: 0,
                move_count: count as u16,
                _reserved: 0,
            }];
            let mut priors = [0.0f32; 256];
            let mut wdls = [Wdl::DRAW; 1];
            barrier.wait();
            client.evaluate_batch(&request, &moves[..count], &mut priors[..count], &mut wdls).unwrap();
            (count, priors, wdls[0])
        })
    };
    let t0 = worker(c0, Arc::clone(&barrier));
    let t1 = worker(c1, Arc::clone(&barrier));
    barrier.wait();
    let (n0, p0, w0) = t0.join().unwrap();
    let (n1, p1, w1) = t1.join().unwrap();
    assert_eq!(n0, n1);
    let expected = 1.0 / n0 as f32;
    for i in 0..n0 {
        assert!((p0[i] - expected).abs() < 1.0e-6);
        assert!((p1[i] - expected).abs() < 1.0e-6);
    }
    let third = 1.0 / 3.0;
    for w in [w0, w1] {
        assert!((w.win - third).abs() < 1.0e-6);
        assert!((w.draw - third).abs() < 1.0e-6);
        assert!((w.loss - third).abs() < 1.0e-6);
    }
    let stats = hub.stats();
    assert_eq!(stats.client_calls, 2);
    assert_eq!(stats.evaluations, 2);
    assert!(stats.backend_batches >= 1 && stats.backend_batches <= 2);
    assert!(stats.average_batch() >= 1.0 && stats.average_batch() <= NN_CPU_BATCH as f64);
}

#[test]
fn shared_inference_client_returns_unavailable_after_hub_shutdown() {
    use russian_draughts_engine::{
        best_cpu_backend, EvaluationError, SharedInferenceConfig, SharedInferenceHub,
    };

    let weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = ModelHeader { architecture: russian_draughts_engine::Architecture::Small, model_family: 11, model_version: 1, weights_crc32: 0 };
    let hub = SharedInferenceHub::spawn(
        weights,
        header,
        best_cpu_backend(),
        SharedInferenceConfig { coalesce_micros: 10 },
    ).unwrap();
    let mut client = hub.client(0).unwrap();
    drop(hub);

    let game = Game::initial();
    let mut moves = [Move::EMPTY; 256];
    let count = generate_moves(game.position(), &mut moves);
    let request = [BatchEvaluationRequest {
        state: EvaluationState::from_game(&game),
        move_offset: 0,
        move_count: count as u16,
        _reserved: 0,
    }];
    let mut priors = [0.0f32; 256];
    let mut wdls = [Wdl::DRAW; 1];
    let result = client.evaluate_batch(&request, &moves[..count], &mut priors[..count], &mut wdls);
    assert!(matches!(result, Err(EvaluationError::Unavailable)));
}

#[test]
fn shared_inference_routes_distinct_nonzero_requests_to_the_right_clients() {
    use std::sync::{Arc, Barrier};
    use std::thread;
    use russian_draughts_engine::{
        best_cpu_backend, load_model, SharedInferenceConfig, SharedInferenceHub,
    };

    let bytes = include_bytes!("../models/bootstrap_a2_v1.rdnn");
    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = load_model(&mut &bytes[..], &mut weights).unwrap();
    let direct_weights = weights.clone();
    let mut direct = CpuNetwork::new_with_backend(&direct_weights, header, best_cpu_backend()).unwrap();

    let mut games = [Game::initial(), Game::initial()];
    let mut first_moves = [Move::EMPTY; 256];
    let n = generate_moves(games[1].position(), &mut first_moves);
    games[1].play(first_moves[(n / 2).min(n - 1)]);

    let mut expected_priors: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    let mut expected_wdl = [Wdl::DRAW; 2];
    let mut move_lists: [Vec<Move>; 2] = [Vec::new(), Vec::new()];
    for i in 0..2 {
        let mut moves = [Move::EMPTY; 256];
        let count = generate_moves(games[i].position(), &mut moves);
        move_lists[i].extend_from_slice(&moves[..count]);
        let req = [BatchEvaluationRequest {
            state: EvaluationState::from_game(&games[i]),
            move_offset: 0,
            move_count: count as u16,
            _reserved: 0,
        }];
        expected_priors[i] = vec![0.0; count];
        let mut w = [Wdl::DRAW; 1];
        direct.evaluate_batch(&req, &move_lists[i], &mut expected_priors[i], &mut w).unwrap();
        expected_wdl[i] = w[0];
    }

    let hub = SharedInferenceHub::spawn(
        weights,
        header,
        best_cpu_backend(),
        SharedInferenceConfig { coalesce_micros: 500 },
    ).unwrap();
    let barrier = Arc::new(Barrier::new(3));
    let mut handles = Vec::new();
    for i in 0..2 {
        let mut client = hub.client(i).unwrap();
        let b = Arc::clone(&barrier);
        let state = EvaluationState::from_game(&games[i]);
        let moves = move_lists[i].clone();
        handles.push(thread::spawn(move || {
            let request = [BatchEvaluationRequest {
                state,
                move_offset: 0,
                move_count: moves.len() as u16,
                _reserved: 0,
            }];
            let mut priors = vec![0.0f32; moves.len()];
            let mut wdls = [Wdl::DRAW; 1];
            b.wait();
            client.evaluate_batch(&request, &moves, &mut priors, &mut wdls).unwrap();
            (priors, wdls[0])
        }));
    }
    barrier.wait();
    for (i, handle) in handles.into_iter().enumerate() {
        let (got_p, got_w) = handle.join().unwrap();
        assert_eq!(got_p.len(), expected_priors[i].len());
        for (a, b) in got_p.iter().zip(&expected_priors[i]) {
            assert!((*a - *b).abs() < 5.0e-6);
        }
        assert!((got_w.win - expected_wdl[i].win).abs() < 5.0e-6);
        assert!((got_w.draw - expected_wdl[i].draw).abs() < 5.0e-6);
        assert!((got_w.loss - expected_wdl[i].loss).abs() < 5.0e-6);
    }
}

#[test]
fn cpu_network_batch_size_sequence_does_not_leak_stale_lanes() {
    use russian_draughts_engine::{best_cpu_backend, load_model, NN_CPU_BATCH};

    let bytes = include_bytes!("../models/bootstrap_a2_v1.rdnn");
    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = load_model(&mut &bytes[..], &mut weights).unwrap();
    let mut scalar = CpuNetwork::new_with_backend(&weights, header, russian_draughts_engine::CpuBackendKind::Scalar).unwrap();
    scalar.set_paired_output_compression(false);
    let mut fast = CpuNetwork::new_with_backend(&weights, header, best_cpu_backend()).unwrap();

    let mut game = Game::initial();
    let mut requests = [BatchEvaluationRequest::EMPTY; NN_CPU_BATCH];
    let mut flat_moves = [Move::EMPTY; NN_CPU_BATCH * 256];
    let mut move_len = 0usize;
    for lane in 0..NN_CPU_BATCH {
        let mut moves = [Move::EMPTY; 256];
        let n = generate_moves(game.position(), &mut moves);
        flat_moves[move_len..move_len + n].copy_from_slice(&moves[..n]);
        requests[lane] = BatchEvaluationRequest {
            state: EvaluationState::from_game(&game),
            move_offset: move_len as u32,
            move_count: n as u16,
            _reserved: 0,
        };
        move_len += n;
        game.play(moves[(lane * 5 + 1) % n]);
    }

    for &active in &[8usize, 1, 7, 2] {
        let req = &requests[..active];
        let end = req.last().map(|r| r.move_offset as usize + r.move_count as usize).unwrap_or(0);
        let moves = &flat_moves[..end];
        let mut ps = vec![0.0f32; moves.len()];
        let mut pf = vec![0.0f32; moves.len()];
        let mut ws = vec![Wdl::DRAW; active];
        let mut wf = vec![Wdl::DRAW; active];
        scalar.evaluate_batch(req, moves, &mut ps, &mut ws).unwrap();
        fast.evaluate_batch(req, moves, &mut pf, &mut wf).unwrap();
        for (a, b) in ps.iter().zip(&pf) {
            assert!((*a - *b).abs() < 5.0e-5, "active={active}: {a} != {b}");
        }
        for i in 0..active {
            assert!((ws[i].win - wf[i].win).abs() < 5.0e-5);
            assert!((ws[i].draw - wf[i].draw).abs() < 5.0e-5);
            assert!((ws[i].loss - wf[i].loss).abs() < 5.0e-5);
        }
    }
}

#[test]
fn network_workspace_does_not_live_on_thread_stack() {
    assert!(std::mem::size_of::<CpuNetwork<'static>>() < 64 * 1024);
}

#[test]
fn compact_layout_validates_exact_payload_capacity_and_legacy_guard() {
    use russian_draughts_engine::{read_model, load_model, Architecture, ModelError};
    let count = Architecture::Compact.weights();
    assert_eq!(count, 346_628);
    assert_eq!(Architecture::Compact.blocks(), 4);
    assert_eq!(Architecture::Compact.channels(), 64);
    // Construct a small valid zero model using the real semantic header.
    let mut bytes = include_bytes!("../models/bootstrap_a2_v1.rdnn")[..64].to_vec();
    bytes[8..10].copy_from_slice(&2u16.to_le_bytes());
    bytes[18..20].copy_from_slice(&4u16.to_le_bytes());
    bytes[28..32].copy_from_slice(&(count as u32).to_le_bytes());
    bytes.resize(64 + count * 4, 0);
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in &bytes[64..] {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    bytes[48..52].copy_from_slice(&(!crc).to_le_bytes());
    let (header, weights) = read_model(bytes.as_slice()).unwrap();
    assert_eq!(header.architecture, Architecture::Compact);
    assert_eq!(weights.len(), count);
    assert!(CpuNetwork::new(&weights, header).is_ok());
    let mut short = vec![0.0; count - 1];
    assert_eq!(load_model(&mut bytes.as_slice(), &mut short), Err(ModelError::CapacityExceeded));
    assert!(read_model(&bytes[..bytes.len()-1]).is_err());
    bytes[8..10].copy_from_slice(&1u16.to_le_bytes());
    assert_eq!(read_model(bytes.as_slice()).unwrap_err(), ModelError::ArchitectureMismatch);
}
