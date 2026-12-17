use std::fs::File;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use russian_draughts_engine::{
    best_cpu_backend, generate_moves, load_model, BatchEvaluationRequest, BatchEvaluator,
    EvaluationState, Game, Move, SharedInferenceConfig, SharedInferenceHub, Wdl,
    NN_WEIGHT_COUNT, DEFAULT_MOVE_BUFFER_CAPACITY,
};

fn main() {
    let model_path = std::env::args().nth(1).unwrap_or_else(|| "models/bootstrap_a2_v1.rdnn".into());
    let workers: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(4);
    let rounds: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(200);
    let coalesce_micros: u64 = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(50);
    if workers == 0 || workers > russian_draughts_engine::SHARED_MAX_CLIENTS {
        panic!("workers must be 1..={}", russian_draughts_engine::SHARED_MAX_CLIENTS);
    }

    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = load_model(&mut File::open(&model_path).expect("cannot open model"), &mut weights)
        .expect("invalid model");
    let backend = best_cpu_backend();
    let hub = SharedInferenceHub::spawn(
        weights,
        header,
        backend,
        SharedInferenceConfig { coalesce_micros },
    ).expect("cannot start shared inference service");

    let barrier = Arc::new(Barrier::new(workers + 1));
    let mut handles = Vec::with_capacity(workers);
    for worker in 0..workers {
        let mut client = hub.client(worker).unwrap();
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let mut game = Game::initial();
            let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
            let mut priors = [0.0f32; DEFAULT_MOVE_BUFFER_CAPACITY];
            let mut wdls = [Wdl::DRAW; 1];
            b.wait();
            for step in 0..rounds {
                let n = generate_moves(game.position(), &mut moves);
                if n == 0 { game = Game::initial(); continue; }
                let req = [BatchEvaluationRequest {
                    state: EvaluationState::from_game(&game),
                    move_offset: 0,
                    move_count: n as u16,
                    _reserved: 0,
                }];
                client.evaluate_batch(&req, &moves[..n], &mut priors[..n], &mut wdls).unwrap();
                let chosen = moves[(step * 5 + worker) % n];
                game.play(chosen);
                if step % 16 == 15 { game = Game::initial(); }
            }
        }));
    }
    let started = Instant::now();
    barrier.wait();
    for h in handles { h.join().unwrap(); }
    let elapsed = started.elapsed().as_secs_f64();
    let stats = hub.stats();
    println!("Бенчмарк общего сервиса NN v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("Вычислительный модуль: {}", hub.backend_name());
    println!("Рабочих потоков      : {workers}");
    println!("Раундов/поток        : {rounds}");
    println!("Окно объединения    : {coalesce_micros} мкс");
    println!("Клиентских вызовов  : {}", stats.client_calls);
    println!("Пакетных вычислений  : {}", stats.backend_batches);
    println!("NN-оценок           : {}", stats.evaluations);
    println!("Средний пакет NN     : {:.2}", stats.average_batch());
    println!("Среднее ожидание    : {:.1} мкс", stats.average_client_wait_micros());
    println!("Среднее вычисление  : {:.1} мкс/пакет", stats.average_compute_micros());
    print!("Пакет -> количество  :");
    for n in 1..stats.batch_histogram.len() {
        if stats.batch_histogram[n] != 0 { print!(" {n}:{}", stats.batch_histogram[n]); }
    }
    println!();
    println!("Общее время         : {elapsed:.3} с");
    if elapsed > 0.0 {
        println!("NN-оценок/с         : {:.1}", stats.evaluations as f64 / elapsed);
    }
}
