//! Test real Rust-to-Torch protocol on multiple histories, both sides and
//! variable legal move counts. CPU serves as the FP32 reference.
use russian_draughts_engine::{best_cpu_backend, generate_moves, read_model,
    BatchEvaluationRequest, BatchEvaluator, CpuNetwork, EvaluationState, Game,
    Move, Position, Side, Wdl, DEFAULT_MOVE_BUFFER_CAPACITY, SharedInferenceHub, SharedInferenceConfig};
use russian_draughts_engine::python_inference::PythonNetwork;
use std::{fs::File, path::Path};

fn compare(a: f32, b: f32) {
    assert!((a-b).abs() <= 2e-5, "CPU {a} differs from Torch {b}");
}
fn main() {
    let device = std::env::var("AZ_TORCH_DEVICE").unwrap_or_else(|_| "cpu".into());
    let python = std::env::var("AZ_PYTHON").unwrap_or_else(|_| "python3".into());
    let script = std::env::var("AZ_TORCH_SCRIPT").unwrap_or_else(|_| "python/inference_worker.py".into());
    let path = std::env::args().nth(1).unwrap_or_else(|| "models/bootstrap_a2_v1.rdnn".into());
    let model = Path::new(&path);
    let script = Path::new(&script);
    let (header, weights) = read_model(&mut File::open(model).unwrap()).unwrap();
    let mut cpu = CpuNetwork::new_with_backend(&weights, header, best_cpu_backend()).unwrap();
    let mut torch = PythonNetwork::spawn(&python, script, model, header, &device).unwrap();
    let mut game = Game::initial();
    let mut requests = Vec::new();
    let mut moves = Vec::new();
    let mut expect_p = Vec::new();
    let mut expect_w = Vec::new();
    for i in 0..32 {
        // Preserve the first 29 histories, then exercise equal endpoints
        // with distinct capture masks, color rotation and mid-turn promotion.
        let king = 1u32 << 9;
        let men = (1u32 << 6) | (1 << 13) | (1 << 14) | (1 << 19);
        if i == 29 {
            game = Game::new(Position { white: king, black: men, kings: king, side_to_move: Side::White });
        } else if i == 30 {
            game = Game::new(Position { white: men.reverse_bits(), black: king.reverse_bits(),
                kings: king.reverse_bits(), side_to_move: Side::Black });
        } else if i == 31 {
            game = Game::new(Position { white: 1 << 20, black: (1 << 25) | (1 << 22),
                kings: 0, side_to_move: Side::White });
        }
        let mut buf = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
        let count = generate_moves(game.position(), &mut buf);
        if i == 29 || i == 30 {
            let last = if i == 29 { 2 } else { 29 };
            let pair: Vec<_> = buf[..count].iter().filter(|m| m.to() == last && m.capture_count() == 3).collect();
            assert_eq!(pair.len(), 2);
            assert_ne!(pair[0].captures(), pair[1].captures());
        } else if i == 31 {
            assert_eq!(count, 2);
            assert!(buf[..count].iter().all(|m| m.promotes() && m.capture_count() == 2));
        }
        if count == 0 { game = Game::initial(); continue; }
        let mut req = BatchEvaluationRequest { state: EvaluationState::from_game(&game),
            move_offset: 0, move_count: count as u16, _reserved: 0 };
        let mut p = vec![0.0; count];
        let mut w = [Wdl::DRAW; 1];
        cpu.evaluate_batch(&[req], &buf[..count], &mut p, &mut w).unwrap();
        expect_p.extend(p);
        expect_w.push(w[0]);
        req.move_offset = moves.len() as u32;
        requests.push(req);
        moves.extend_from_slice(&buf[..count]);
        game.play(buf[(i*7+3)%count]);
    }
    assert!(requests.len() > 8);
    let mut actual_p = vec![0.0; moves.len()];
    let mut actual_w = vec![Wdl::DRAW; requests.len()];
    torch.evaluate_batch(&requests, &moves, &mut actual_p, &mut actual_w).unwrap();
    for (&a,&b) in expect_p.iter().zip(&actual_p) { compare(a,b); }
    for (a,b) in expect_w.iter().zip(&actual_w) {
        compare(a.win,b.win); compare(a.draw,b.draw); compare(a.loss,b.loss);
    }
    drop(torch);
    let hub = SharedInferenceHub::spawn_python(&python, script, model, header, &device,
        requests.len(), 32, SharedInferenceConfig { coalesce_micros: 3000 }).unwrap();
    // Force distinct requests to arrive concurrently.
    let barrier = std::sync::Barrier::new(requests.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (i, &original) in requests.iter().enumerate() {
            let start = original.move_offset as usize;
            let local_moves = &moves[start..start+original.move_count as usize];
            let local_p = &expect_p[start..start+original.move_count as usize];
            let expected = expect_w[i];
            let barrier = &barrier;
            let mut client = hub.client(i).unwrap();
            handles.push(scope.spawn(move || {
                let req = BatchEvaluationRequest { move_offset: 0, ..original };
                let mut p = vec![0.; local_moves.len()];
                let mut w = [Wdl::DRAW; 1];
                barrier.wait();
                client.evaluate_batch(&[req], local_moves, &mut p, &mut w).unwrap();
                for (&a,&b) in local_p.iter().zip(&p) { compare(a,b); }
                compare(expected.win,w[0].win); compare(expected.draw,w[0].draw); compare(expected.loss,w[0].loss);
            }));
        }
        for h in handles { h.join().unwrap(); }
    });
    let stats = hub.stats();
    assert_eq!(stats.evaluations, requests.len() as u64);
    println!("Rust/Torch parity OK: {} positions, {} moves, shared batches {}, average {:.2}",
        requests.len(), moves.len(), stats.backend_batches, stats.average_batch());
}
