//! Experimental persistent Python/Torch inference process. The protocol is
//! little-endian and never serializes Rust struct layout.
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Duration;
use std::process::{Child, Command, Stdio};

use crate::nn::{encode_compact_state, COMPACT_STATE_BYTES};
use crate::{encode_state, BatchEvaluationRequest, BatchEvaluator, CacheEpoch,
    EvaluationError, ModelError, ModelHeader, Move, Wdl, NN_INPUT_PLANES, NN_CELLS};

pub const GPU_MAX_BATCH: usize = 256;
pub const GPU_MAX_CLIENTS: usize = 32;

// Compact is the accepted production path; dense remains a diagnostic control.
#[derive(Clone, Copy)]
enum Ipc {
    Dense,
    Compact,
}

impl Ipc {
    fn from_env() -> Result<Self, ModelError> {
        match std::env::var("AZ_TORCH_IPC") {
            Err(std::env::VarError::NotPresent) => Ok(Self::Compact),
            Ok(value) if value == "dense" => Ok(Self::Dense),
            Ok(value) if value == "compact" => Ok(Self::Compact),
            _ => Err(ModelError::ArchitectureMismatch),
        }
    }

    fn name(self) -> &'static str {
        match self { Self::Dense => "dense", Self::Compact => "compact" }
    }

    fn magic(self) -> &'static [u8; 4] {
        match self { Self::Dense => b"AZG1", Self::Compact => b"AZG2" }
    }
}

// The caller owns the child, while a single I/O thread owns the pipes. A
// deadline therefore covers pipe writes, flushes AND reads (including hello).
// No protocol retry is possible after a partial request or response.
struct Exchange {
    packet: Vec<u8>,
    reply: Vec<u8>,
}

pub struct PythonNetwork {
    child: Child,
    send: Option<Sender<Exchange>>,
    receive: Receiver<io::Result<Exchange>>,
    timeout: Duration,
    ipc: Ipc,
    epoch: CacheEpoch,
    packet: Vec<u8>,
    reply: Vec<u8>,
}

impl PythonNetwork {
    pub fn spawn(python: &str, script: &Path, model: &Path, header: ModelHeader,
                 device: &str) -> Result<Self, ModelError> {
        if device != "cpu" && device != "cuda" { return Err(ModelError::ArchitectureMismatch); }
        let timeout = match std::env::var("AZ_TORCH_TIMEOUT_SECS") {
            Ok(value) => value.parse::<u64>().ok().filter(|n| (1..=300).contains(n))
                .map(Duration::from_secs).ok_or(ModelError::Io)?,
            Err(std::env::VarError::NotPresent) => Duration::from_secs(120),
            Err(_) => return Err(ModelError::Io),
        };
        Self::spawn_with_timeout(python, script, model, header, device, timeout, Ipc::from_env()?)
    }

    fn spawn_with_timeout(python: &str, script: &Path, model: &Path, header: ModelHeader,
                          device: &str, timeout: Duration, ipc: Ipc) -> Result<Self, ModelError> {
        let mut child = Command::new(python).arg("-u").arg(script).arg(model)
            .arg(device).env("AZ_TORCH_IPC", ipc.name()).stdin(Stdio::piped()).stdout(Stdio::piped())
            .stderr(Stdio::inherit()).spawn().map_err(|_| ModelError::Io)?;
        let mut input = BufWriter::new(child.stdin.take().expect("piped stdin"));
        let mut output = BufReader::new(child.stdout.take().expect("piped stdout"));
        let (send, jobs) = mpsc::channel::<Exchange>();
        let (done, receive) = mpsc::channel();
        if thread::Builder::new().name("rdz-torch-io".into()).spawn(move || {
            while let Ok(mut job) = jobs.recv() {
                let result = input.write_all(&job.packet).and_then(|_| input.flush())
                    .and_then(|_| output.read_exact(&mut job.reply));
                let failed = result.is_err();
                if done.send(result.map(|_| job)).is_err() || failed {
                    break;
                }
            }
        }).is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(ModelError::Io);
        }
        let mut net = Self { child, send: Some(send), receive, timeout, ipc,
            epoch: CacheEpoch::for_weights(header.model_family, header.model_version, header.weights_crc32),
            packet: Vec::new(), reply: Vec::new() };
        net.exchange(24).map_err(|_| ModelError::Io)?;
        let hello = &net.reply;
        if &hello[..4] != ipc.magic() {
            return Err(ModelError::ProtocolMismatch);
        }
        if u64::from_le_bytes(hello[4..12].try_into().unwrap()) != header.model_family
            || u64::from_le_bytes(hello[12..20].try_into().unwrap()) != header.model_version {
            return Err(ModelError::ModelIdentityMismatch);
        }
        if u32::from_le_bytes(hello[20..24].try_into().unwrap()) != header.weights_crc32 {
            return Err(ModelError::ChecksumMismatch);
        }
        Ok(net)
    }

    fn stop(&mut self) {
        self.send.take();
        // Closing the child releases its pipe endpoints. Do not join the
        // I/O thread: an inherited pipe in a misbehaving child may stay open.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn exchange(&mut self, reply_len: usize) -> Result<(), EvaluationError> {
        let send = self.send.as_ref().ok_or(EvaluationError::Unavailable)?;
        self.reply.resize(reply_len, 0);
        let job = Exchange {
            packet: std::mem::take(&mut self.packet),
            reply: std::mem::take(&mut self.reply),
        };
        if send.send(job).is_ok() {
            if let Ok(Ok(job)) = self.receive.recv_timeout(self.timeout) {
                self.packet = job.packet;
                self.reply = job.reply;
                return Ok(());
            }
        }
        eprintln!("Torch inference I/O failed or exceeded {:?}; stopping worker", self.timeout);
        self.stop();
        Err(EvaluationError::Unavailable)
    }

}

impl Drop for PythonNetwork {
    fn drop(&mut self) {
        self.stop();
    }
}

impl BatchEvaluator for PythonNetwork {
    fn cache_epoch(&self) -> CacheEpoch { self.epoch }

    fn evaluate_batch(&mut self, requests: &[BatchEvaluationRequest], moves: &[Move],
                      priors: &mut [f32], wdls: &mut [Wdl]) -> Result<(), EvaluationError> {
        if requests.is_empty() { return Ok(()); }
        if requests.len() > GPU_MAX_BATCH || priors.len() < moves.len()
            || wdls.len() < requests.len() { return Err(EvaluationError::InvalidOutput); }
        let mut offset = 0;
        for req in requests {
            let count = req.move_count as usize;
            if req.move_offset as usize != offset || count > crate::DEFAULT_MOVE_BUFFER_CAPACITY
                || offset + count > moves.len() { return Err(EvaluationError::InvalidOutput); }
            offset += count;
        }
        if offset != moves.len() { return Err(EvaluationError::InvalidOutput); }
        self.packet.clear();
        self.packet.extend_from_slice(&(requests.len() as u32).to_le_bytes());
        let mut state = [0f32; NN_INPUT_PLANES * NN_CELLS];
        let mut compact = [0u8; COMPACT_STATE_BYTES];
        for req in requests {
            self.packet.extend_from_slice(&(req.move_count as u32).to_le_bytes());
            self.packet.push(if req.state.position().side_to_move == crate::Side::White { 0 } else { 1 });
            match self.ipc {
                Ipc::Dense => {
                    encode_state(&req.state, &mut state);
                    for value in state { self.packet.extend_from_slice(&value.to_le_bytes()); }
                }
                Ipc::Compact => {
                    encode_compact_state(&req.state, &mut compact);
                    self.packet.extend_from_slice(&compact);
                }
            }
            let start = req.move_offset as usize;
            for mv in &moves[start..start + req.move_count as usize] {
                self.packet.extend_from_slice(&mv.raw().to_le_bytes());
            }
        }
        self.exchange((requests.len()*3 + moves.len())*4)?;
        // First pass: validate every distribution before mutating caller buffers.
        let valid = |xs: &[f32]| xs.iter().all(|x| x.is_finite() && *x >= 0.0 && *x <= 1.0)
            && (xs.is_empty() || (xs.iter().sum::<f32>() - 1.0).abs() <= 1e-4);
        let valid_reply = {
            let mut values = self.reply.chunks_exact(4).map(|s| f32::from_le_bytes(s.try_into().unwrap()));
            let mut ok = true;
            for _ in requests {
                let a = [values.next().unwrap(), values.next().unwrap(), values.next().unwrap()];
                ok &= valid(&a);
            }
            for req in requests {
                let mut sum = 0.0f32;
                for _ in 0..req.move_count {
                    let x = values.next().unwrap();
                    ok &= x.is_finite() && (0.0..=1.0).contains(&x);
                    sum += x;
                }
                ok &= req.move_count == 0 || (sum - 1.0).abs() <= 1e-4;
            }
            ok
        };
        if !valid_reply {
            self.stop();
            return Err(EvaluationError::InvalidOutput);
        }
        let mut values = self.reply.chunks_exact(4).map(|s| f32::from_le_bytes(s.try_into().unwrap()));
        for w in &mut wdls[..requests.len()] {
            *w = Wdl { win: values.next().unwrap(), draw: values.next().unwrap(), loss: values.next().unwrap() };
        }
        for (p, x) in priors[..moves.len()].iter_mut().zip(values) { *p = x; }
        Ok(())
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::Architecture;
    use std::fs;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn script(contents: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "az-hung-worker-{}-{}.sh", std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
        fs::write(&path, contents).unwrap();
        path
    }

    fn header() -> ModelHeader {
        ModelHeader { architecture: Architecture::Small, model_family: 0,
            model_version: 0, weights_crc32: 0 }
    }

    #[test]
    fn handshake_has_a_deadline() {
        let path = script("while :; do :; done\n");
        let started = Instant::now();
        let result = PythonNetwork::spawn_with_timeout("sh", &path, Path::new("unused"),
            header(), "cpu", Duration::from_millis(200), Ipc::Dense);
        fs::remove_file(path).unwrap();
        assert!(matches!(result, Err(ModelError::Io)));
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn rejects_wrong_ipc_magic() {
        let path = script(&format!("printf 'AZG1{}'\nwhile :; do :; done\n",
            "\\000".repeat(20)));
        let result = PythonNetwork::spawn_with_timeout("sh", &path, Path::new("unused"),
            header(), "cpu", Duration::from_secs(2), Ipc::Compact);
        fs::remove_file(path).unwrap();
        assert!(matches!(result, Err(ModelError::ProtocolMismatch)));
    }

    #[test]
    fn stalled_read_is_fatal() {
        let path = script(&format!("printf 'AZG1{}'\nwhile :; do :; done\n",
            "\\000".repeat(20)));
        let mut network = PythonNetwork::spawn_with_timeout("sh", &path, Path::new("unused"),
            header(), "cpu", Duration::from_secs(2), Ipc::Dense).unwrap();
        fs::remove_file(path).unwrap();
        network.timeout = Duration::from_millis(200);
        let started = Instant::now();
        assert_eq!(network.exchange(4), Err(EvaluationError::Unavailable));
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn stalled_write_is_fatal() {
        let path = script(&format!("printf 'AZG1{}'\nwhile :; do :; done\n",
            "\\000".repeat(20)));
        let mut network = PythonNetwork::spawn_with_timeout("sh", &path, Path::new("unused"),
            header(), "cpu", Duration::from_secs(2), Ipc::Dense).unwrap();
        fs::remove_file(path).unwrap();
        network.timeout = Duration::from_millis(200);
        network.packet.resize(2 * 1024 * 1024, 0);
        let started = Instant::now();
        assert_eq!(network.exchange(4), Err(EvaluationError::Unavailable));
        assert_eq!(network.exchange(4), Err(EvaluationError::Unavailable));
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}
