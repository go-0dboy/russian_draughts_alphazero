use std::fs::{create_dir_all, read_dir, read_to_string, remove_file, rename, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use russian_draughts_engine::{
    load_model, run_self_play_batched, write_dataset, BatchEvaluationRequest, BatchSearchWorkspace,
    CpuNetwork, DatasetMetadata, EvalBucket, Game, MctsConfig, MctsEdge, MctsEngine, MctsNode,
    MctsScratch, Move, NoAdjudicator, PendingEvaluation, PolicyTarget, SearchError, SelfPlayBuffer,
    SelfPlayConfig, SelfPlayError, SelfPlayOutcome, SelfPlayStopReason, TrainingSample, TtBucket, Wdl,
    DEFAULT_MOVE_BUFFER_CAPACITY, INVALID_EDGE, INVALID_NODE, MAX_SEARCH_DEPTH, NN_WEIGHT_COUNT,
};

const BATCH: usize = 8;

fn parse_arg<T: std::str::FromStr>(index: usize, name: &str, default: T) -> T {
    match std::env::args().nth(index) {
        Some(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("некорректный аргумент {name}: {value}")),
        None => default,
    }
}

fn valid_run_id(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn default_run_id() -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    format!("{:x}_{:08x}_{}", now.as_secs(), now.subsec_nanos(), std::process::id())
}

fn game_id_from_name(name: &str) -> Option<u64> {
    let rest = name.strip_prefix("game_")?.strip_suffix(".rdz")?;
    rest.parse().ok()
}

fn next_game_id(worker_dir: &Path) -> u64 {
    let mut max_id = None;
    if let Ok(entries) = read_dir(worker_dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                if let Some(id) = game_id_from_name(name) {
                    max_id = Some(max_id.map_or(id, |old: u64| old.max(id)));
                }
            }
        }
    }
    let log_path = worker_dir.join("games.tsv");
    if let Ok(text) = read_to_string(log_path) {
        for line in text.lines() {
            if line.starts_with('#') || line.trim().is_empty() { continue; }
            if let Some(first) = line.split('\t').next() {
                if let Ok(id) = first.parse::<u64>() {
                    max_id = Some(max_id.map_or(id, |old| old.max(id)));
                }
            }
        }
    }
    max_id.map_or(0, |id| id + 1)
}

fn ensure_worker_meta(path: &Path, expected: &str) -> io::Result<()> {
    match OpenOptions::new().write(true).create_new(true).open(path) {
        Ok(mut file) => {
            file.write_all(expected.as_bytes())?;
            file.sync_all()?;
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            let actual = read_to_string(path)?;
            if actual == expected {
                Ok(())
            } else {
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "existing worker.meta does not match current self-play settings",
                ))
            }
        }
        Err(e) => Err(e),
    }
}

fn append_log(path: &Path, line: &str) -> io::Result<()> {
    let new_file = !path.exists();
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    if new_file {
        f.write_all(b"#game_id\tseed\tstatus\toutcome\tplies\tsamples\tpolicies\tcrc32\tfile\tdetail\n")?;
    }
    f.write_all(line.as_bytes())?;
    f.write_all(b"\n")?;
    f.sync_data()
}

fn atomic_write_shard(
    worker_dir: &Path,
    game_id: u64,
    samples: &[TrainingSample],
    policies: &[PolicyTarget],
    metadata: DatasetMetadata,
) -> Result<(PathBuf, russian_draughts_engine::DatasetHeader), String> {
    let final_path = worker_dir.join(format!("game_{game_id:08}.rdz"));
    if final_path.exists() {
        return Err(format!("refusing to overwrite existing shard {}", final_path.display()));
    }
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let temp_path = worker_dir.join(format!(
        ".game_{game_id:08}.{}.{}.tmp",
        std::process::id(), nonce
    ));
    let result = (|| -> Result<_, String> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .map_err(|e| format!("cannot create temp shard: {e}"))?;
        let header = write_dataset(&mut file, samples, policies, metadata)
            .map_err(|e| format!("dataset validation/write failed: {e:?}"))?;
        file.sync_all().map_err(|e| format!("temp shard sync failed: {e}"))?;
        // The shard is fully written and synced before it becomes visible.
        // Each worker_id is a single-writer namespace; different workers publish
        // into different directories. Re-check immediately before the atomic
        // same-directory rename so resume can never replace an existing shard.
        if final_path.exists() {
            return Err(format!("refusing to overwrite existing shard {}", final_path.display()));
        }
        rename(&temp_path, &final_path)
            .map_err(|e| format!("cannot atomically publish shard: {e}"))?;
        // Best-effort directory sync makes the rename durable on Unix-like filesystems.
        if let Ok(dir) = File::open(worker_dir) {
            let _ = dir.sync_all();
        }
        Ok((final_path.clone(), header))
    })();
    let _ = remove_file(&temp_path);
    result
}

fn outcome_name(outcome: Option<SelfPlayOutcome>) -> &'static str {
    match outcome {
        Some(SelfPlayOutcome::Win(russian_draughts_engine::Side::White)) => "WhiteWin",
        Some(SelfPlayOutcome::Win(russian_draughts_engine::Side::Black)) => "BlackWin",
        Some(SelfPlayOutcome::Draw) => "Draw",
        None => "None",
    }
}

fn outcome_name_ru(outcome: Option<SelfPlayOutcome>) -> &'static str {
    match outcome {
        Some(SelfPlayOutcome::Win(russian_draughts_engine::Side::White)) => "победа белых",
        Some(SelfPlayOutcome::Win(russian_draughts_engine::Side::Black)) => "победа чёрных",
        Some(SelfPlayOutcome::Draw) => "ничья",
        None => "без результата",
    }
}

fn main() {
    if std::env::args().count() > 9 {
        panic!("лишние аргументы для nn_selfplay_series");
    }
    let model_path = std::env::args().nth(1).unwrap_or_else(|| "models/bootstrap_a2_v1.rdnn".to_string());
    let replay_root = PathBuf::from(std::env::args().nth(2).unwrap_or_else(|| "replay".to_string()));
    let games: u32 = parse_arg(3, "games", 8);
    let simulations: u32 = parse_arg(4, "simulations_per_move", 800);
    let max_plies: u16 = parse_arg(5, "max_plies", 256);
    let base_seed: u64 = parse_arg(6, "base_seed", 0x5E1F_2026_0922_0001);
    let run_id = std::env::args().nth(7).unwrap_or_else(default_run_id);
    let worker_id: u32 = parse_arg(8, "worker_id", 0);
    if !valid_run_id(&run_id) { panic!("run_id может содержать только A-Z a-z 0-9 - _"); }

    let run_dir = replay_root.join(format!("run_{run_id}"));
    let worker_dir = run_dir.join(format!("worker_{worker_id:04}"));
    create_dir_all(&worker_dir).expect("cannot create replay worker directory");

    let mut weights = vec![0.0f32; NN_WEIGHT_COUNT];
    let header = load_model(&mut File::open(&model_path).expect("cannot open model"), &mut weights)
        .expect("invalid model");
    let mut evaluator = CpuNetwork::new(&weights, header).expect("cannot construct CPU network");

    let meta = format!(
        "format=1\nrun_id={run_id}\nworker_id={worker_id}\nmodel_family=0x{:016x}\nmodel_version={}\n\
         simulations_per_move={simulations}\nmax_plies={max_plies}\nbase_seed=0x{base_seed:016x}\n\
         temperature=1.0\ntemperature_plies=20\nroot_dirichlet_alpha=0.3\nroot_noise_fraction=0.25\n",
        header.model_family, header.model_version,
    );
    ensure_worker_meta(&worker_dir.join("worker.meta"), &meta).expect("cannot create/validate worker.meta");
    let log_path = worker_dir.join("games.tsv");
    let first_game_id = next_game_id(&worker_dir);

    let mut nodes = vec![MctsNode::EMPTY; 32768];
    let mut edges = vec![MctsEdge::EMPTY; 262144];
    let mut tt = vec![TtBucket::EMPTY; 16384];
    let mut eval = vec![EvalBucket::EMPTY; 8192];
    let mut policy_cache = vec![0.0f32; 524288];
    let mut scratch = MctsScratch::new();
    let mut engine = MctsEngine::new(
        &mut nodes, &mut edges, &mut tt, &mut eval, &mut policy_cache, &mut scratch,
        MctsConfig::default(),
    );
    let mut requests = [BatchEvaluationRequest::EMPTY; BATCH];
    let mut wdls = [Wdl::DRAW; BATCH];
    let mut pending = [PendingEvaluation::EMPTY; BATCH];
    let mut batch_moves = [Move::EMPTY; BATCH * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut batch_priors = [0.0f32; BATCH * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut path_nodes = [INVALID_NODE; BATCH * (MAX_SEARCH_DEPTH + 1)];
    let mut path_edges = [INVALID_EDGE; BATCH * MAX_SEARCH_DEPTH];
    let mut workspace = BatchSearchWorkspace::new(
        &mut requests, &mut wdls, &mut pending, &mut batch_moves, &mut batch_priors,
        &mut path_nodes, &mut path_edges,
    ).expect("invalid workspace");
    let mut samples = vec![TrainingSample::EMPTY; max_plies as usize + 1];
    let mut policies = vec![PolicyTarget::EMPTY; (max_plies as usize + 1) * DEFAULT_MOVE_BUFFER_CAPACITY];
    let mut adjudicator = NoAdjudicator;
    let started = Instant::now();
    let mut completed = 0u32;
    let mut truncated = 0u32;
    let mut adjudication = 0u32;
    let mut errors = 0u32;
    let mut total_samples = 0u64;
    let mut total_policies = 0u64;

    for local_index in 0..games as u64 {
        let game_id = first_game_id + local_index;
        let game_seed = base_seed
            ^ (worker_id as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ game_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        engine.reset();
        let mut buffer = SelfPlayBuffer::new(&mut samples, &mut policies);
        let mut game = Game::initial();
        let result = run_self_play_batched(
            &mut engine, &mut game, &mut evaluator, &mut adjudicator, &mut buffer, &mut workspace,
            SelfPlayConfig {
                simulations_per_move: simulations,
                max_plies,
                seed: game_seed,
                ..SelfPlayConfig::default()
            },
        );

        match result {
            Ok(result) if result.outcome.is_some() && result.stop_reason == SelfPlayStopReason::Completed => {
                match atomic_write_shard(
                    &worker_dir, game_id, buffer.samples(), buffer.policies(),
                    DatasetMetadata { model_family: header.model_family, model_version: header.model_version },
                ) {
                    Ok((path, ds)) => {
                        completed += 1;
                        total_samples += ds.sample_count as u64;
                        total_policies += ds.policy_count as u64;
                        let line = format!(
                            "{game_id}\t0x{game_seed:016x}\tCompleted\t{}\t{}\t{}\t{}\t{:08x}\t{}\t-",
                            outcome_name(result.outcome), result.plies, ds.sample_count, ds.policy_count,
                            ds.payload_crc32, path.file_name().unwrap().to_string_lossy(),
                        );
                        append_log(&log_path, &line).expect("cannot append games log");
                        println!(
                            "игра {game_id:08}: {}, ходов={}, позиций={}, файл={}",
                            outcome_name_ru(result.outcome), result.plies, ds.sample_count, path.display()
                        );
                    }
                    Err(detail) => {
                        errors += 1;
                        let line = format!(
                            "{game_id}\t0x{game_seed:016x}\tWriteError\t{}\t{}\t0\t0\t00000000\t-\t{}",
                            outcome_name(result.outcome), result.plies, detail.replace('\t', " ")
                        );
                        let _ = append_log(&log_path, &line);
                        eprintln!("игра {game_id:08}: ошибка записи .rdz: {detail}");
                    }
                }
            }
            Ok(result) => {
                truncated += 1;
                let line = format!(
                    "{game_id}\t0x{game_seed:016x}\t{:?}\t{}\t{}\t0\t0\t00000000\t-\ttraining shard not published",
                    result.stop_reason, outcome_name(result.outcome), result.plies
                );
                append_log(&log_path, &line).expect("cannot append games log");
                println!("игра {game_id:08}: остановлена {:?}, ходов={}, .rdz не опубликован", result.stop_reason, result.plies);
            }
            Err(SelfPlayError::Search(SearchError::AdjudicationRequired(reason))) => {
                adjudication += 1;
                let detail = format!("AdjudicationRequired({reason:?})");
                let line = format!(
                    "{game_id}\t0x{game_seed:016x}\tAdjudicationRequired\tNone\t0\t0\t0\t00000000\t-\t{detail}"
                );
                append_log(&log_path, &line).expect("cannot append games log");
                eprintln!("игра {game_id:08}: {detail}; продолжаю серию");
            }
            Err(err) => {
                errors += 1;
                let detail = format!("{err:?}").replace('\t', " ");
                let line = format!(
                    "{game_id}\t0x{game_seed:016x}\tError\tNone\t0\t0\t0\t00000000\t-\t{detail}"
                );
                append_log(&log_path, &line).expect("cannot append games log");
                eprintln!("игра {game_id:08}: {detail}; продолжаю серию");
            }
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    let avg_policy = if total_samples == 0 { 0.0 } else { total_policies as f64 / total_samples as f64 };
    println!();
    println!("Последовательная self-play серия русских шашек v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("==================================================");
    println!("Запуск / воркер                  : {run_id} / {worker_id}");
    println!("Вычислительный модуль NN         : {}", evaluator.backend_name());
    println!("Симуляций MCTS на ход            : {simulations}");
    println!("Максимум ходов в партии          : {max_plies}");
    if games == 0 {
        println!("ID игр                           : нет");
    } else {
        println!("ID игр                           : {first_game_id}..{}", first_game_id + games as u64 - 1);
    }
    println!("Опубликовано / лимит             : {completed} / {truncated}");
    println!("Внешнее решение / ошибки         : {adjudication} / {errors}");
    println!("Позиций / записей политики       : {total_samples} / {total_policies}");
    println!("Среднее ходов политики/позицию   : {avg_policy:.2}");
    println!("Каталог результата               : {}", worker_dir.display());
    println!("Общее время                      : {elapsed:.3} с ({:.2} мин)", elapsed / 60.0);
    if elapsed > 0.0 {
        println!("Опубликованных игр/час           : {:.2}", completed as f64 * 3600.0 / elapsed);
        println!("Обучающих позиций/с              : {:.2}", total_samples as f64 / elapsed);
    }
    if errors == 0 && truncated == 0 && adjudication == 0 {
        println!("Итог                              : все запрошенные игры успешно опубликованы");
    } else {
        println!("Итог                              : не все игры дали файлы .rdz; см. games.tsv");
    }
}
