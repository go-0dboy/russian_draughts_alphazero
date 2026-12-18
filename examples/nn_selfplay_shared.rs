use std::fs::{create_dir_all, read_dir, read_to_string, remove_file, hard_link, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use russian_draughts_engine::{
    read_model, run_self_play_batched, write_dataset, BatchEvaluationRequest, BatchSearchWorkspace,
    best_cpu_backend, DatasetMetadata, EvalBucket, Game, MctsConfig, MctsEdge, MctsEngine, MctsNode,
    MctsScratch, Move, endgame::RoadArbiter, PendingEvaluation, PolicyTarget, SearchError, SelfPlayBuffer,
    SelfPlayConfig, SelfPlayError, SelfPlayOutcome, SelfPlayStopReason, TrainingSample, TtBucket, Wdl,
    DEFAULT_MOVE_BUFFER_CAPACITY, INVALID_EDGE, INVALID_NODE, MAX_SEARCH_DEPTH, NN_CPU_BATCH,
    SharedInferenceConfig, SharedInferenceHub, SharedInferenceClient, SHARED_MAX_CLIENTS,
};

const BATCH: usize = 8;
const NODE_CAPACITY: usize = 32768;
const EDGE_CAPACITY: usize = 262144;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StorageConfig {
    tt_buckets: usize,
    eval_buckets: usize,
    policy_values: usize,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self { tt_buckets: 16384, eval_buckets: 8192, policy_values: 524288 }
    }
}

impl StorageConfig {
    fn from_env() -> Self {
        fn read(name: &str, default: usize) -> usize {
            match std::env::var(name) {
                Ok(value) => value.parse().unwrap_or_else(|_| panic!("invalid {name}: {value}")),
                Err(std::env::VarError::NotPresent) => default,
                Err(err) => panic!("invalid {name}: {err}"),
            }
        }
        let d = Self::default();
        let cfg = Self {
            tt_buckets: read("AZ_MCTS_TT_BUCKETS", d.tt_buckets),
            eval_buckets: read("AZ_MCTS_EVAL_BUCKETS", d.eval_buckets),
            policy_values: read("AZ_MCTS_POLICY_VALUES", d.policy_values),
        };
        assert!(cfg.valid(), "invalid MCTS storage capacity: {cfg:?}");
        cfg
    }

    fn valid(self) -> bool {
        (64..=65536).contains(&self.tt_buckets) && self.tt_buckets.is_power_of_two()
            && (64..=65536).contains(&self.eval_buckets) && self.eval_buckets.is_power_of_two()
            && (DEFAULT_MOVE_BUFFER_CAPACITY..=russian_draughts_engine::tt::MAX_POLICY_VALUES)
                .contains(&self.policy_values)
    }

    fn fixed_bytes(self) -> usize {
        use std::mem::size_of;
        NODE_CAPACITY * size_of::<MctsNode>() + EDGE_CAPACITY * size_of::<MctsEdge>()
            + self.tt_buckets * size_of::<TtBucket>() + self.eval_buckets * size_of::<EvalBucket>()
            + self.policy_values * size_of::<f32>()
    }

    fn metadata(self) -> String {
        format!("tt_buckets={}\neval_buckets={}\npolicy_values={}\nnode_capacity={}\nedge_capacity={}\n",
            self.tt_buckets, self.eval_buckets, self.policy_values, NODE_CAPACITY, EDGE_CAPACITY)
    }
}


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

fn next_run_game_id(run_dir: &Path) -> u64 {
    let mut max_id = None;
    if let Ok(workers) = read_dir(run_dir) {
        for worker in workers.flatten() {
            let worker_dir = worker.path();
            if !worker_dir.is_dir() { continue; }
            if let Ok(entries) = read_dir(&worker_dir) {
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
        russian_draughts_engine::dataset::validate_game_trajectory(samples)
            .map_err(|e| format!("invalid completed game: {e:?}"))?;
        let header = write_dataset(&mut file, samples, policies, metadata)
            .map_err(|e| format!("dataset validation/write failed: {e:?}"))?;
        file.sync_all().map_err(|e| format!("temp shard sync failed: {e}"))?;
        // A same-directory hard link publishes without the rename-overwrite
        // race, even if a non-cooperating process creates the destination.
        hard_link(&temp_path, &final_path)
            .map_err(|e| format!("cannot atomically publish shard: {e}"))?;
        let dir = File::open(worker_dir).map_err(|e| format!("open shard directory: {e}"))?;
        dir.sync_all().map_err(|e| format!("sync shard directory: {e}"))?;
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

#[derive(Debug, Default)]
struct WorkerSummary {
    completed_games: u32,
    published_shards: u32,
    white_wins: u32,
    black_wins: u32,
    draws: u32,
    truncated: u32,
    adjudication: u32,
    leaf_cutoffs: u64,
    proved: u64,
    proof_nodes: u64,
    errors: u32,
    samples: u64,
    policies: u64,
    stats_games: u32,
    searches: u64,
    simulations: u64,
    tt_hits: u64,
    tt_misses: u64,
    eval_cache_hits: u64,
    eval_cache_misses: u64,
    root_edge_visits: u64,
    storage: russian_draughts_engine::mcts::MctsStorageStats,
}

impl WorkerSummary {
    fn add_search_stats(&mut self, result: &russian_draughts_engine::SelfPlayResult) {
        self.stats_games = self.stats_games.saturating_add(1);
        self.searches = self.searches.saturating_add(result.stats.searches as u64);
        self.simulations = self.simulations.saturating_add(result.stats.simulations);
        self.tt_hits = self.tt_hits.saturating_add(result.stats.tt_hits);
        self.tt_misses = self.tt_misses.saturating_add(result.stats.tt_misses);
        self.eval_cache_hits = self.eval_cache_hits.saturating_add(result.stats.eval_cache_hits);
        self.eval_cache_misses = self.eval_cache_misses.saturating_add(result.stats.eval_cache_misses);
        self.root_edge_visits = self.root_edge_visits.saturating_add(result.stats.root_edge_visits);
    }

    fn add_outcome(&mut self, outcome: Option<SelfPlayOutcome>) {
        self.completed_games = self.completed_games.saturating_add(1);
        match outcome {
            Some(SelfPlayOutcome::Win(russian_draughts_engine::Side::White)) => {
                self.white_wins = self.white_wins.saturating_add(1);
            }
            Some(SelfPlayOutcome::Win(russian_draughts_engine::Side::Black)) => {
                self.black_wins = self.black_wins.saturating_add(1);
            }
            Some(SelfPlayOutcome::Draw) => {
                self.draws = self.draws.saturating_add(1);
            }
            None => {}
        }
    }
}

fn run_worker(
    mut evaluator: SharedInferenceClient,
    header: russian_draughts_engine::nn::ModelHeader,
    replay_root: PathBuf,
    game_ids: Vec<u64>,
    simulations: u32,
    max_plies: u16,
    base_seed: u64,
    run_id: String,
    worker_id: u32,
    inference: String,
    storage: StorageConfig,
) -> WorkerSummary {
    let run_dir = replay_root.join(format!("run_{run_id}"));
    let worker_dir = run_dir.join(format!("worker_{worker_id:04}"));
    create_dir_all(&worker_dir).expect("cannot create replay worker directory");
    let temperature_plies = std::env::var("AZ_TEMPERATURE_PLIES")
        .map(|s| s.parse::<u16>().expect("invalid AZ_TEMPERATURE_PLIES"))
        .unwrap_or(SelfPlayConfig::default().temperature_plies);
    let meta = format!(
        "format=2\nrun_id={run_id}\nworker_id={worker_id}\nmodel_family=0x{:016x}\nmodel_version={}\n\
         simulations_per_move={simulations}\nmax_plies={max_plies}\nbase_seed=0x{base_seed:016x}\n\
         root_proof=road_v1\ninterior_adjudication=nn_cutoff_v1\nseed_schema=logical_game_v3\ninference={inference}\ntemperature=1.0\ntemperature_plies={temperature_plies}\nroot_dirichlet_alpha=0.3\nroot_noise_fraction=0.25\n",
        header.model_family, header.model_version,
    );
    let meta = meta + &storage.metadata();
    ensure_worker_meta(&worker_dir.join("worker.meta"), &meta).expect("cannot create/validate worker.meta");
    let log_path = worker_dir.join("games.tsv");

    let mut nodes = vec![MctsNode::EMPTY; NODE_CAPACITY];
    let mut edges = vec![MctsEdge::EMPTY; EDGE_CAPACITY];
    let mut tt = vec![TtBucket::EMPTY; storage.tt_buckets];
    let mut eval = vec![EvalBucket::EMPTY; storage.eval_buckets];
    let mut policy_cache = vec![0.0f32; storage.policy_values];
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
    let mut adjudicator = RoadArbiter::default();
    let mut summary = WorkerSummary::default();

    for game_id in game_ids {
        // Logical game identity and seed are independent of worker topology.
        // Re-running a clean benchmark with 4/6/8 workers therefore evaluates
        // the same game set; workers only schedule those logical games.
        let game_seed = base_seed
            ^ game_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        engine.reset();
        let mut buffer = SelfPlayBuffer::new(&mut samples, &mut policies);
        let mut game = Game::initial();
        let result = run_self_play_batched(
            &mut engine, &mut game, &mut evaluator, &mut adjudicator, &mut buffer, &mut workspace,
            SelfPlayConfig {
                simulations_per_move: simulations,
                max_plies,
                temperature_plies,
                seed: game_seed,
                ..SelfPlayConfig::default()
            },
        );

        match result {
            Ok(result) if result.outcome.is_some() && result.stop_reason == SelfPlayStopReason::Completed => {
                summary.add_search_stats(&result);
                summary.add_outcome(result.outcome);
                match atomic_write_shard(
                    &worker_dir, game_id, buffer.samples(), buffer.policies(),
                    DatasetMetadata { model_family: header.model_family, model_version: header.model_version },
                ) {
                    Ok((path, ds)) => {
                        summary.published_shards = summary.published_shards.saturating_add(1);
                        summary.samples += ds.sample_count as u64;
                        summary.policies += ds.policy_count as u64;
                        let line = format!(
                            "{game_id}\t0x{game_seed:016x}\tCompleted\t{}\t{}\t{}\t{}\t{:08x}\t{}\t-",
                            outcome_name(result.outcome), result.plies, ds.sample_count, ds.policy_count,
                            ds.payload_crc32, path.file_name().unwrap().to_string_lossy(),
                        );
                        append_log(&log_path, &line).expect("cannot append games log");
                        println!(
                            "воркер {worker_id:02}, игра {game_id:08}: {}, ходов={}, позиций={}",
                            outcome_name_ru(result.outcome), result.plies, ds.sample_count
                        );
                    }
                    Err(detail) => {
                        summary.errors += 1;
                        let line = format!(
                            "{game_id}\t0x{game_seed:016x}\tWriteError\t{}\t{}\t0\t0\t00000000\t-\t{}",
                            outcome_name(result.outcome), result.plies, detail.replace('\t', " ")
                        );
                        let _ = append_log(&log_path, &line);
                        eprintln!("воркер {worker_id:02}, игра {game_id:08}: ошибка записи .rdz: {detail}");
                    }
                }
            }
            Ok(result) => {
                summary.add_search_stats(&result);
                summary.truncated += 1;
                let line = format!(
                    "{game_id}\t0x{game_seed:016x}\t{:?}\t{}\t{}\t0\t0\t00000000\t-\ttraining shard not published",
                    result.stop_reason, outcome_name(result.outcome), result.plies
                );
                append_log(&log_path, &line).expect("cannot append games log");
                eprintln!(
                    "воркер {worker_id:02}, игра {game_id:08}: остановлена по лимиту, ходов={}, .rdz не опубликован",
                    result.plies
                );
            }
            Err(SelfPlayError::Search(SearchError::AdjudicationRequired(reason))) => {
                summary.adjudication += 1;
                let detail = format!("AdjudicationRequired({reason:?})");
                let line = format!(
                    "{game_id}\t0x{game_seed:016x}\tAdjudicationRequired\tNone\t0\t0\t0\t00000000\t-\t{detail}"
                );
                append_log(&log_path, &line).expect("cannot append games log");
                eprintln!(
                    "воркер {worker_id:02}, игра {game_id:08}: требуется внешнее решение окончания ({reason:?})"
                );
            }
            Err(err) => {
                summary.errors += 1;
                let detail = format!("{err:?}").replace('\t', " ");
                let line = format!(
                    "{game_id}\t0x{game_seed:016x}\tError\tNone\t0\t0\t0\t00000000\t-\t{detail}"
                );
                append_log(&log_path, &line).expect("cannot append games log");
                eprintln!("воркер {worker_id:02}, игра {game_id:08}: ошибка self-play: {detail}");
            }
        }
    }
    summary.proved = adjudicator.proved;
    summary.proof_nodes = adjudicator.nodes;
    summary.leaf_cutoffs = adjudicator.cutoffs;
    summary.storage = engine.storage_stats();
    summary
}

fn parse_selected_ids(raw: &str, games: u32) -> Result<Vec<u64>, &'static str> {
    let mut ids = raw.split(',').map(|item| item.trim().parse::<u64>())
        .collect::<Result<Vec<_>, _>>().map_err(|_| "invalid AZ_GAME_IDS")?;
    ids.sort_unstable();
    if ids.windows(2).any(|w| w[0] == w[1]) { return Err("duplicate game ID"); }
    if ids.len() != games as usize || ids.last() == Some(&u64::MAX) {
        return Err("AZ_GAME_IDS must contain exactly games distinct IDs below u64::MAX");
    }
    Ok(ids)
}

#[test]
fn diagnostic_ids_are_unique_and_complete() {
    assert_eq!(parse_selected_ids("92,26,59", 3).unwrap(), vec![26,59,92]);
    assert!(parse_selected_ids("1,1", 2).is_err());
    assert!(parse_selected_ids("2,", 2).is_err());
    assert!(parse_selected_ids("1,2", 3).is_err());
}

#[cfg(unix)]
fn lock_run(run_dir: &Path) -> io::Result<File> {
    use std::os::unix::io::AsRawFd;
    extern "C" { fn flock(fd: std::os::raw::c_int, operation: std::os::raw::c_int) -> std::os::raw::c_int; }
    let file = OpenOptions::new().read(true).write(true).create(true).open(run_dir.join(".run.lock"))?;
    // SAFETY: fd belongs to a live File; Unix flock does not retain pointers.
    // LOCK_EX | LOCK_NB. The kernel releases this lock when the File is closed,
    // including process termination. Never unlink the lock file.
    if unsafe { flock(file.as_raw_fd(), 2 | 4) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(file)
}

#[cfg(not(unix))]
fn lock_run(_: &Path) -> io::Result<File> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "shared self-play requires Unix run locking"))
}

#[cfg(unix)]
#[test]
fn same_run_rejects_second_writer() {
    let dir = std::env::temp_dir().join(format!("az-run-lock-{}", default_run_id()));
    create_dir_all(&dir).unwrap();
    let first = lock_run(&dir).unwrap();
    assert!(lock_run(&dir).is_err());
    drop(first);
    drop(lock_run(&dir).unwrap());
    std::fs::remove_dir_all(dir).unwrap();
}

fn main() {
    if std::env::args().count() > 11 {
        panic!("лишние аргументы: в v0.19.1 повторное использование MCTS-дерева удалено; последний аргумент — coalesce_micros");
    }
    let model_path = std::env::args().nth(1).unwrap_or_else(|| "models/bootstrap_a2_v1.rdnn".to_string());
    let replay_root = PathBuf::from(std::env::args().nth(2).unwrap_or_else(|| "replay".to_string()));
    let games: u32 = parse_arg(3, "games", 16);
    let simulations: u32 = parse_arg(4, "simulations_per_move", 800);
    let max_plies: u16 = parse_arg(5, "max_plies", 256);
    let base_seed: u64 = parse_arg(6, "base_seed", 0x5E1F_2026_0922_1300);
    let run_id = std::env::args().nth(7).unwrap_or_else(default_run_id);
    let workers: usize = parse_arg(8, "workers", 4);
    let services: usize = parse_arg(9, "services", workers.min(2));
    let coalesce_micros: u64 = parse_arg(10, "coalesce_micros", 50);
    let storage = StorageConfig::from_env();
    if !valid_run_id(&run_id) { panic!("run_id может содержать только A-Z a-z 0-9 - _"); }
    if workers == 0 || services == 0 || services > workers { panic!("требуется 1 <= services <= workers"); }


    let (header, weights) = read_model(&mut File::open(&model_path).expect("cannot open model"))
        .expect("invalid model");
    let backend = best_cpu_backend();
    let python_device = std::env::var("AZ_TORCH_DEVICE").ok();
    let backend_batch = if python_device.is_some() {
        std::env::var("AZ_TORCH_BATCH").unwrap_or_else(|_| "128".into()).parse::<usize>().expect("invalid AZ_TORCH_BATCH")
    } else { NN_CPU_BATCH };
    let slot_limit = if python_device.is_some() { russian_draughts_engine::python_inference::GPU_MAX_CLIENTS } else { SHARED_MAX_CLIENTS };
    assert!(workers <= services * slot_limit, "too many clients per inference service");
    if python_device.is_some() { assert_eq!(services, 1, "Torch uses one inference service"); }
    let inference = if let Some(ref device) = python_device {
        format!("torch_{device}_batch{backend_batch}_coalesce{coalesce_micros}_crc{:08x}", header.weights_crc32)
    } else { format!("shared_cpu_{}_coalesce{coalesce_micros}_crc{:08x}", backend.name(), header.weights_crc32) };
    let mut hubs = Vec::with_capacity(services);
    for _ in 0..services {
        let hub = if let Some(ref device) = python_device {
            let python = std::env::var("AZ_PYTHON").unwrap_or_else(|_| "python3".into());
            let script = std::env::var("AZ_TORCH_SCRIPT").unwrap_or_else(|_| "python/inference_worker.py".into());
            SharedInferenceHub::spawn_python(&python, std::path::Path::new(&script),
                std::path::Path::new(&model_path), header, device, workers, backend_batch,
                SharedInferenceConfig { coalesce_micros })
        } else {
            SharedInferenceHub::spawn(weights.clone(), header, backend, SharedInferenceConfig { coalesce_micros })
        }.expect("cannot start shared inference service");
        hubs.push(hub);
    }
    // CPU services own their copies and Torch has already loaded the file.
    drop(weights);

    let run_dir = replay_root.join(format!("run_{run_id}"));
    let diagnostic = std::env::var_os("AZ_GAME_IDS");
    if diagnostic.is_some() {
        create_dir_all(&replay_root).expect("cannot create diagnostic root");
        std::fs::create_dir(&run_dir).expect("diagnostic run requires a new run ID");
    } else {
        create_dir_all(&run_dir).expect("cannot create replay run directory");
    }
    let _run_lock = lock_run(&run_dir).expect("another process owns this replay run (or filesystem does not support flock)");
    if !run_dir.join("run.meta").exists() && next_run_game_id(&run_dir) > 0 {
        panic!("existing replay run has no run.meta; use a new run ID");
    }
    let temperature = std::env::var("AZ_TEMPERATURE_PLIES")
        .map(|s| s.parse::<u16>().expect("invalid AZ_TEMPERATURE_PLIES"))
        .unwrap_or(SelfPlayConfig::default().temperature_plies);
    let meta = format!("engine={}\nrun_id={run_id}\nfamily={:016x}\nversion={}\ncrc={:08x}\nseed={base_seed}\nsims={simulations}\nmax_plies={max_plies}\nworkers={workers}\nservices={services}\ntemperature_plies={temperature}\ninference={inference}\n",
        russian_draughts_engine::ENGINE_VERSION, header.model_family, header.model_version, header.weights_crc32);
    let meta = meta + &storage.metadata();
    ensure_worker_meta(&run_dir.join("run.meta"), &meta).expect("cannot create/validate run.meta");
    let mut worker_games: Vec<Vec<u64>> = (0..workers).map(|_| Vec::new()).collect();
    if let Some(raw) = diagnostic {
        let ids = parse_selected_ids(raw.to_str().expect("invalid ID encoding"), games)
            .expect("bad diagnostic game list");
        for (offset, id) in ids.into_iter().enumerate() {
            worker_games[offset % workers].push(id);
        }
    } else {
        let first_game_id = next_run_game_id(&run_dir);
        for offset in 0..games as u64 {
            worker_games[offset as usize % workers].push(first_game_id + offset);
        }
    }

    let started = Instant::now();
    let mut handles = Vec::with_capacity(workers);
    for (worker, game_ids) in worker_games.into_iter().enumerate() {
        if game_ids.is_empty() { continue; }
        let service_index = worker % services;
        let client_slot = worker / services;
        let client = hubs[service_index].client(client_slot).expect("invalid inference client slot");
        let replay = replay_root.clone();
        let run = run_id.clone();
        let inference = inference.clone();
        handles.push(thread::Builder::new()
            .name(format!("rdz-selfplay-{worker}"))
            .spawn(move || run_worker(
                client, header, replay, game_ids, simulations, max_plies, base_seed, run, worker as u32, inference, storage,
            ))
            .expect("cannot spawn self-play worker"));
    }

    let mut total = WorkerSummary::default();
    for handle in handles {
        let s = handle.join().expect("self-play worker panicked");
        total.completed_games += s.completed_games;
        total.published_shards += s.published_shards;
        total.white_wins += s.white_wins;
        total.black_wins += s.black_wins;
        total.draws += s.draws;
        total.truncated += s.truncated;
        total.proved += s.proved;
        total.proof_nodes += s.proof_nodes;
        total.leaf_cutoffs += s.leaf_cutoffs;
        total.adjudication += s.adjudication;
        total.errors += s.errors;
        total.samples += s.samples;
        total.policies += s.policies;
        total.stats_games += s.stats_games;
        total.searches += s.searches;
        total.simulations += s.simulations;
        total.tt_hits += s.tt_hits;
        total.tt_misses += s.tt_misses;
        total.eval_cache_hits += s.eval_cache_hits;
        total.eval_cache_misses += s.eval_cache_misses;
        total.root_edge_visits += s.root_edge_visits;
        total.storage.merge(s.storage);
    }
    let mut backend_batches = 0u64;
    let mut evaluations = 0u64;
    let mut client_calls = 0u64;
    let mut client_wait_nanos = 0u64;
    let mut compute_nanos = 0u64;
    let mut batch_histogram = [0u64; russian_draughts_engine::python_inference::GPU_MAX_BATCH + 1];
    for hub in &hubs {
        let s = hub.stats();
        backend_batches += s.backend_batches;
        evaluations += s.evaluations;
        client_calls += s.client_calls;
        client_wait_nanos = client_wait_nanos.saturating_add(s.client_wait_nanos);
        compute_nanos = compute_nanos.saturating_add(s.compute_nanos);
        let mut n = 1usize;
        while n <= backend_batch {
            batch_histogram[n] += s.batch_histogram[n];
            n += 1;
        }
    }
    let avg_batch = if backend_batches == 0 { 0.0 } else { evaluations as f64 / backend_batches as f64 };
    let batch_fill = avg_batch * 100.0 / backend_batch as f64;
    let elapsed = started.elapsed().as_secs_f64();
    let completion_rate = if games == 0 { 0.0 } else { total.completed_games as f64 * 100.0 / games as f64 };
    let published_rate = if games == 0 { 0.0 } else { total.published_shards as f64 * 100.0 / games as f64 };
    let avg_policy = if total.samples == 0 { 0.0 } else { total.policies as f64 / total.samples as f64 };
    let cache_total = total.eval_cache_hits.saturating_add(total.eval_cache_misses);
    let cache_hit_rate = if cache_total == 0 { 0.0 } else { total.eval_cache_hits as f64 * 100.0 / cache_total as f64 };
    let tt_total = total.tt_hits.saturating_add(total.tt_misses);
    let tt_hit_rate = if tt_total == 0 { 0.0 } else { total.tt_hits as f64 * 100.0 / tt_total as f64 };

    println!();
    println!("Самоигра AlphaZero для русских шашек — общий сервис NN v{}", russian_draughts_engine::ENGINE_VERSION);
    println!("===============================================================");
    println!("Конфигурация");
    println!("  Запуск                         : {run_id}");
    println!("  Модель                         : {model_path}");
    println!("  Запрошено игр                  : {games}");
    println!("  Потоков self-play              : {workers}");
    println!("  Сервисов NN                    : {services}");
    println!("  Вычислительный модуль NN       : {}", hubs[0].backend_name());
    println!("  Симуляций MCTS на ход          : {simulations}");
    println!("  Максимум ходов в партии        : {max_plies}");
    println!("  Окно объединения NN-запросов   : {coalesce_micros} мкс");

    println!();
    println!("Результаты игр");
    println!("  Завершено партий               : {} из {} ({completion_rate:.1}%)", total.completed_games, games);
    println!("    победы белых                 : {}", total.white_wins);
    println!("    победы чёрных                : {}", total.black_wins);
    println!("    ничьи                        : {}", total.draws);
    println!("  Опубликовано файлов .rdz       : {} ({published_rate:.1}%)", total.published_shards);
    println!("  Остановлено по лимиту          : {}", total.truncated);
    println!("  Требуют внешнего решения исхода: {}", total.adjudication);
    println!("  Доказано исходов / узлов поиска: {} / {}", total.proved, total.proof_nodes);
    println!("  Оценок спорных ветвей сетью    : {}", total.leaf_cutoffs);
    println!("  Ошибки                         : {}", total.errors);

    println!();
    println!("Данные обучения");
    println!("  Обучающих позиций              : {}", total.samples);
    println!("  Записей политики               : {}", total.policies);
    println!("  Среднее ходов политики/позицию : {avg_policy:.2}");

    println!();
    println!("Поиск MCTS (статистика доступна для {}/{} попыток)", total.stats_games, games);
    println!("  Поисков                        : {}", total.searches);
    println!("  Успешных симуляций             : {}", total.simulations);
    println!("  Посещений root-рёбер           : {}", total.root_edge_visits);
    println!("  TT buckets / eval buckets     : {} / {}", storage.tt_buckets, storage.eval_buckets);
    println!("  Policy values / worker         : {}", storage.policy_values);
    println!("  Fixed arenas bytes / worker    : {}", storage.fixed_bytes());
    println!("  Peak used nodes/edges/policy   : {} / {} / {}", total.storage.peak_nodes,
        total.storage.peak_edges, total.storage.peak_policy_values);
    println!("  TT/NN replacements, resets     : {} / {} / {}", total.storage.tt_replacements,
        total.storage.eval_replacements, total.storage.policy_resets);
    println!("  TT: попадания / промахи        : {} / {} ({tt_hit_rate:.1}% попаданий)", total.tt_hits, total.tt_misses);
    println!("  Кэш NN: попадания / промахи    : {} / {} ({cache_hit_rate:.1}% попаданий)", total.eval_cache_hits, total.eval_cache_misses);
    if total.stats_games < games {
        println!("  Примечание                     : кэш/TT выше не включают попытки, где поиск завершился ошибкой или потребовал внешнего решения");
    }

    println!();
    println!("Нейросеть и общий сервис вычислений");
    println!("  Клиентских вызовов             : {client_calls}");
    println!("  Вычислено NN-позиций           : {evaluations}");
    println!("  Пакетных вычислений NN         : {backend_batches}");
    println!("  Средний пакет NN               : {avg_batch:.2} из {backend_batch} ({batch_fill:.1}% заполнения)");
    if client_calls > 0 {
        println!("  Среднее ожидание запроса       : {:.3} мс", client_wait_nanos as f64 / client_calls as f64 / 1_000_000.0);
    }
    if backend_batches > 0 {
        println!("  Среднее вычисление пакета      : {:.3} мс", compute_nanos as f64 / backend_batches as f64 / 1_000_000.0);
    }
    print!("  Размер пакета -> количество    :");
    let mut n = 1usize;
    while n <= backend_batch {
        if batch_histogram[n] != 0 { print!(" {n}:{}", batch_histogram[n]); }
        n += 1;
    }
    println!();

    println!();
    println!("Производительность");
    println!("  Общее время                    : {elapsed:.3} с ({:.2} мин)", elapsed / 60.0);
    if elapsed > 0.0 {
        println!("  Завершённых игр/час            : {:.2}", total.completed_games as f64 * 3600.0 / elapsed);
        println!("  Опубликованных .rdz/час        : {:.2}", total.published_shards as f64 * 3600.0 / elapsed);
        println!("  Обучающих позиций/с            : {:.2}", total.samples as f64 / elapsed);
        println!("  NN-оценок/с                    : {:.2}", evaluations as f64 / elapsed);
    }

    println!();
    println!("Итог");
    if total.errors != 0 {
        println!("  ВНИМАНИЕ: обнаружено {} ошибок. Перед обучением проверь games.tsv и сообщения выше.", total.errors);
    } else if total.published_shards != games {
        println!("  Запуск технически завершён без ошибок, но для обучения опубликовано {} из {} игр.", total.published_shards, games);
        if total.adjudication != 0 {
            println!("  Причина: {} игр требуют внешнего арбитра или табличной базы; такие партии намеренно не записываются как ничьи.", total.adjudication);
        }
        if total.truncated != 0 {
            println!("  Причина: {} игр достигли технического лимита; для них нет подтверждённого результата партии.", total.truncated);
        }
    } else {
        println!("  Все {} игр завершены и опубликованы; ошибок и технических остановок нет.", games);
    }
    if cache_total != 0 {
        println!("  Кэш NN повторно использовал {:.1}% уже известных оценок в тех играх, для которых доступна статистика поиска.", cache_hit_rate);
    }
    println!("  Средняя загрузка пакета NN: {batch_fill:.1}%.");

    // Linux VmHWM is per Rust process (all workers, not Python child).
    let peak_rss_bytes = read_to_string("/proc/self/status").ok().and_then(|status| {
        status.lines().find_map(|line| {
            line.strip_prefix("VmHWM:")?.split_whitespace().next()?.parse::<u64>().ok()
        })
    }).unwrap_or(0).saturating_mul(1024);
    println!(concat!("{{\"games\":{},\"published\":{},\"errors\":{},\"truncated\":{},\"adjudication\":{},\"leaf_cutoffs\":{},\"proved\":{},\"proof_nodes\":{},",
        "\"tt_buckets\":{},\"eval_buckets\":{},\"policy_values\":{},\"fixed_bytes_per_worker\":{},\"rust_peak_rss_bytes\":{},",
        "\"tt_hits\":{},\"tt_misses\":{},\"eval_cache_hits\":{},\"eval_cache_misses\":{},\"searches\":{},\"simulations\":{},\"root_edge_visits\":{},\"stats_games\":{},",
        "\"tt_replacements\":{},\"eval_replacements\":{},\"policy_resets\":{},\"peak_nodes\":{},\"peak_edges\":{},\"peak_policy_values\":{}}}"),
        games, total.published_shards, total.errors, total.truncated, total.adjudication, total.leaf_cutoffs, total.proved, total.proof_nodes,
        storage.tt_buckets, storage.eval_buckets, storage.policy_values, storage.fixed_bytes(), peak_rss_bytes,
        total.tt_hits, total.tt_misses, total.eval_cache_hits, total.eval_cache_misses, total.searches, total.simulations, total.root_edge_visits, total.stats_games,
        total.storage.tt_replacements, total.storage.eval_replacements, total.storage.policy_resets, total.storage.peak_nodes,
        total.storage.peak_edges, total.storage.peak_policy_values);
    if total.errors > 0 || total.published_shards == 0 {
        std::process::exit(1);
    }
}

#[test]
fn storage_capacity_guards_and_parity() {
    use russian_draughts_engine::{NoAdjudicator, UniformEvaluator, SearchDecision};

    let baseline = StorageConfig::default();
    let smaller = StorageConfig { tt_buckets: 1024, ..baseline };
    let larger = StorageConfig { eval_buckets: 32768, ..baseline };
    let both = StorageConfig { tt_buckets: 1024, eval_buckets: 32768, ..baseline };
    assert!(smaller.valid() && larger.valid() && both.valid());
    assert!(!(StorageConfig { tt_buckets: 1000, ..baseline }).valid());
    assert!(!(StorageConfig { eval_buckets: 0, ..baseline }).valid());
    assert!(!(StorageConfig { policy_values: 1, ..baseline }).valid());
    assert!(smaller.fixed_bytes() < baseline.fixed_bytes());
    assert!(larger.fixed_bytes() > baseline.fixed_bytes());

    // A deterministic independent CPU evaluator: verify root action,
    // priors, visits and values at the full 800-simulation budget.
    // Preserve evaluation cache across played moves, as in self-play.
    fn trace(cfg: StorageConfig) -> Vec<(u64, u32, Vec<(u64,u32,u32,u32)>)> {
        let mut nodes = vec![MctsNode::EMPTY; NODE_CAPACITY];
        let mut edges = vec![MctsEdge::EMPTY; EDGE_CAPACITY];
        let mut tt = vec![TtBucket::EMPTY; cfg.tt_buckets];
        let mut eval = vec![EvalBucket::EMPTY; cfg.eval_buckets];
        let mut policy = vec![0.0; cfg.policy_values];
        let mut scratch = MctsScratch::new();
        let mut engine = MctsEngine::new(&mut nodes,&mut edges,&mut tt,&mut eval,
                                         &mut policy,&mut scratch,MctsConfig::default());
        let mut evaluator = UniformEvaluator;
        let mut adjudicator = NoAdjudicator;
        let mut game = Game::initial();
        let mut result = Vec::new();
        for _ in 0..4 {
            engine.reset_search_graph();
            let search = engine.search(&mut game, &mut evaluator, &mut adjudicator, 800).unwrap();
            assert!(search.stop_reason.is_none());
            assert_eq!(search.stats.simulations, 800);
            let decision = match search.decision {
                SearchDecision::Move(mv) => mv,
                _ => panic!("unexpected early terminal/draw claim"),
            };
            let root = engine.node(search.root);
            let edges = (0..root.edge_count as usize).map(|i| {
                let edge = engine.root_edge(search.root, i).unwrap();
                (edge.mv.raw(), edge.visits, edge.prior.to_bits(), edge.value_sum.to_bits())
            }).collect();
            result.push((decision.raw(), search.root_value.to_bits(), edges));
            game.play(decision);
        }
        let stats = engine.storage_stats();
        assert!(stats.peak_nodes > 0 && stats.peak_nodes <= NODE_CAPACITY);
        assert!(stats.peak_edges > 0 && stats.peak_edges <= EDGE_CAPACITY);
        assert!(stats.peak_policy_values > 0 && stats.peak_policy_values <= cfg.policy_values);
        result
    }

    let expected = trace(baseline);
    for cfg in [smaller, larger, both] { assert_eq!(trace(cfg), expected); }
}
