use std::fs::File;
use std::hint::black_box;
use std::time::Instant;

use russian_draughts_engine::{
    best_cpu_backend, generate_moves, load_model, BatchEvaluationRequest, BatchEvaluator,
    CpuBackendKind, CpuNetwork, EvaluationState, Game, Move, Wdl, NN_CPU_BATCH, NN_WEIGHT_COUNT,
    DEFAULT_MOVE_BUFFER_CAPACITY,
};

fn make_batch() -> (Vec<BatchEvaluationRequest>, Vec<Move>) {
    let mut game = Game::initial();
    let mut requests = Vec::with_capacity(NN_CPU_BATCH);
    let mut flat_moves = Vec::new();
    for step in 0..NN_CPU_BATCH {
        let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
        let n = generate_moves(game.position(), &mut moves);
        assert!(n > 0);
        let offset = flat_moves.len();
        flat_moves.extend_from_slice(&moves[..n]);
        requests.push(BatchEvaluationRequest {
            state: EvaluationState::from_game(&game),
            move_offset: offset as u32,
            move_count: n as u16,
            _reserved: 0,
        });
        let chosen = moves[(step * 3 + 1) % n];
        game.play(chosen);
    }
    (requests, flat_moves)
}

fn compare(
    scalar: &mut CpuNetwork<'_>,
    fast: &mut CpuNetwork<'_>,
    requests: &[BatchEvaluationRequest],
    moves: &[Move],
) {
    let mut ps = vec![0.0f32; moves.len()];
    let mut pf = vec![0.0f32; moves.len()];
    let mut ws = vec![Wdl::DRAW; requests.len()];
    let mut wf = vec![Wdl::DRAW; requests.len()];
    scalar.evaluate_batch(requests, moves, &mut ps, &mut ws).unwrap();
    fast.evaluate_batch(requests, moves, &mut pf, &mut wf).unwrap();
    let mut max_prior = 0.0f32;
    for (a, b) in ps.iter().zip(&pf) {
        max_prior = max_prior.max((a - b).abs());
    }
    let mut max_wdl = 0.0f32;
    for (a, b) in ws.iter().zip(&wf) {
        max_wdl = max_wdl.max((a.win - b.win).abs());
        max_wdl = max_wdl.max((a.draw - b.draw).abs());
        max_wdl = max_wdl.max((a.loss - b.loss).abs());
    }
    println!("Проверка точности: max |prior|={max_prior:.3e}, max |WDL|={max_wdl:.3e}");
}

fn bench(
    net: &mut CpuNetwork<'_>,
    requests: &[BatchEvaluationRequest],
    moves: &[Move],
    rounds: usize,
) -> f64 {
    let mut priors = vec![0.0f32; moves.len()];
    let mut wdls = vec![Wdl::DRAW; requests.len()];
    for _ in 0..3 {
        net.evaluate_batch(requests, moves, &mut priors, &mut wdls).unwrap();
    }
    let started = Instant::now();
    for _ in 0..rounds {
        net.evaluate_batch(
            black_box(requests),
            black_box(moves),
            black_box(&mut priors),
            black_box(&mut wdls),
        ).unwrap();
    }
    let secs = started.elapsed().as_secs_f64();
    black_box(priors[0]);
    requests.len() as f64 * rounds as f64 / secs
}

fn main() {
    let model_path = std::env::args().nth(1).unwrap_or_else(|| "models/bootstrap_a2_v1.rdnn".into());
    let rounds: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(30);
    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = load_model(&mut File::open(&model_path).expect("cannot open model"), &mut weights)
        .expect("invalid model");
    let selected = best_cpu_backend();
    let mut scalar = CpuNetwork::new_with_backend(&weights, header, CpuBackendKind::Scalar).unwrap();
    // Keep one full 64-channel path as the numerical reference so conformance
    // also validates the structural paired-output compression when available.
    scalar.set_paired_output_compression(false);
    let mut fast = CpuNetwork::new_with_backend(&weights, header, selected).unwrap();
    let mut fast_full = CpuNetwork::new_with_backend(&weights, header, selected).unwrap();
    fast_full.set_paired_output_compression(false);
    let (requests, moves) = make_batch();
    println!("Бенчмарк вычислителя NN для русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("Выбранный вычислитель            : {} (AVX2 при batch=1 использует scalar)", selected.name());
    println!("SIMD-позиций в полном пакете     : {NN_CPU_BATCH}");
    println!("Пропущено тождественных residual-блоков: {}/{}",
        fast.identity_residual_block_count(), russian_draughts_engine::NN_RESIDUAL_BLOCKS);
    println!("Сжатие парных выходных каналов   : доступно={} включено={}",
        fast.paired_output_compression_available(), fast.paired_output_compression_enabled());
    compare(&mut scalar, &mut fast, &requests, &moves);

    if fast.paired_output_compression_available() {
        let full_rate = bench(&mut fast_full, &requests, &moves, rounds);
        let compressed_rate = bench(&mut fast, &requests, &moves, rounds);
        println!(
            "Парные выходы A/B, пакет 8: полный={full_rate:.1} поз/с  сжатый={compressed_rate:.1} поз/с  ускорение={:.2}x",
            compressed_rate / full_rate
        );
    }

    for &n in &[8usize, 1, 7, 2, 4] {
        let req = &requests[..n];
        let move_end = req.last().map(|r| r.move_offset as usize + r.move_count as usize).unwrap_or(0);
        let mv = &moves[..move_end];
        let scalar_rate = bench(&mut scalar, req, mv, rounds);
        let fast_rate = bench(&mut fast, req, mv, rounds);
        println!(
            "Пакет {n}: scalar={scalar_rate:.1} поз/с  {}={fast_rate:.1} поз/с  ускорение={:.2}x",
            selected.name(), fast_rate / scalar_rate
        );
    }
}
