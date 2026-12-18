//! Validate complete game shards using the same legal-move generator as MCTS.
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use russian_draughts_engine::{read_dataset, PolicyTarget, TrainingSample,
    DATASET_HEADER_SIZE, DATASET_POLICY_SIZE, DATASET_SAMPLE_SIZE,
    DEFAULT_MOVE_BUFFER_CAPACITY};
use russian_draughts_engine::dataset::validate_game_trajectory;

fn validate(path: &Path) -> Result<(), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let mut reader = BufReader::new(file);
    let mut bytes = [0; DATASET_HEADER_SIZE as usize];
    reader.read_exact(&mut bytes).map_err(|e| e.to_string())?;
    let samples = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
    let policies = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
    // Bound allocations from untrusted header fields before decoding.
    if samples == 0 || samples > 4096 || policies > samples * DEFAULT_MOVE_BUFFER_CAPACITY
        || size != DATASET_HEADER_SIZE as u64 + samples as u64 * DATASET_SAMPLE_SIZE as u64
            + policies as u64 * DATASET_POLICY_SIZE as u64 {
        return Err("invalid complete game size".into());
    }
    reader.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut games = vec![TrainingSample::EMPTY; samples];
    let mut moves = vec![PolicyTarget::EMPTY; policies];
    read_dataset(&mut reader, &mut games, &mut moves).map_err(|e| format!("{e:?}"))?;
    validate_game_trajectory(&games).map_err(|e| format!("{e:?}"))
}

fn main() {
    // One absolute path per line; avoids ARG_MAX for large replay windows.
    let mut count = 0usize;
    for result in io::stdin().lock().lines() {
        let path = result.expect("read replay path");
        if let Err(err) = validate(Path::new(&path)) {
            eprintln!("{path}: {err}");
            std::process::exit(1);
        }
        count += 1;
    }
    if count == 0 {
        eprintln!("no game shards");
        std::process::exit(1);
    }
    println!("RDZ legal actions and trajectories OK: {count} games");
}
