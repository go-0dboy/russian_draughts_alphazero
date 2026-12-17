//! Experimental persistent Python/Torch inference process. The protocol is
//! little-endian and never serializes Rust struct layout.
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::{encode_state, BatchEvaluationRequest, BatchEvaluator, CacheEpoch,
    EvaluationError, ModelError, ModelHeader, Move, Wdl, NN_INPUT_PLANES, NN_CELLS};

pub const GPU_MAX_BATCH: usize = 256;
pub const GPU_MAX_CLIENTS: usize = 32;

pub struct PythonNetwork {
    child: Child,
    input: BufWriter<ChildStdin>,
    output: BufReader<ChildStdout>,
    epoch: CacheEpoch,
    packet: Vec<u8>,
    reply: Vec<u8>,
}

impl PythonNetwork {
    pub fn spawn(python: &str, script: &Path, model: &Path, header: ModelHeader,
                 device: &str) -> Result<Self, ModelError> {
        if device != "cpu" && device != "cuda" { return Err(ModelError::ArchitectureMismatch); }
        let mut child = Command::new(python).arg("-u").arg(script).arg(model)
            .arg(device).stdin(Stdio::piped()).stdout(Stdio::piped())
            .stderr(Stdio::inherit()).spawn().map_err(|_| ModelError::Io)?;
        let input = BufWriter::new(child.stdin.take().expect("piped stdin"));
        let output = BufReader::new(child.stdout.take().expect("piped stdout"));
        let mut net = Self { child, input, output,
            epoch: CacheEpoch::new(header.model_family, header.model_version),
            packet: Vec::new(), reply: Vec::new() };
        let mut hello = [0; 24];
        net.output.read_exact(&mut hello).map_err(|_| ModelError::Io)?;
        if &hello[..4] != b"AZG1"
            || u64::from_le_bytes(hello[4..12].try_into().unwrap()) != header.model_family
            || u64::from_le_bytes(hello[12..20].try_into().unwrap()) != header.model_version
            || u32::from_le_bytes(hello[20..24].try_into().unwrap()) != header.weights_crc32 {
            return Err(ModelError::ChecksumMismatch);
        }
        Ok(net)
    }
}

impl Drop for PythonNetwork {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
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
        for req in requests {
            encode_state(&req.state, &mut state);
            self.packet.extend_from_slice(&(req.move_count as u32).to_le_bytes());
            self.packet.push(if req.state.position().side_to_move == crate::Side::White { 0 } else { 1 });
            for value in state { self.packet.extend_from_slice(&value.to_le_bytes()); }
            let start = req.move_offset as usize;
            for mv in &moves[start..start + req.move_count as usize] {
                self.packet.extend_from_slice(&mv.raw().to_le_bytes());
            }
        }
        self.input.write_all(&self.packet).and_then(|_| self.input.flush())
            .map_err(|_| EvaluationError::Unavailable)?;
        self.reply.resize((requests.len()*3 + moves.len())*4, 0);
        self.output.read_exact(&mut self.reply).map_err(|_| EvaluationError::Unavailable)?;
        let mut values = self.reply.chunks_exact(4).map(|s| f32::from_le_bytes(s.try_into().unwrap()));
        // Validate the entire reply before making it available to MCTS.
        let valid = |xs: &[f32]| xs.iter().all(|x| x.is_finite() && *x >= 0.0 && *x <= 1.0)
            && (xs.is_empty() || (xs.iter().sum::<f32>() - 1.0).abs() <= 1e-4);
        for w in &mut wdls[..requests.len()] {
            let a = [values.next().unwrap(), values.next().unwrap(), values.next().unwrap()];
            if !valid(&a) { return Err(EvaluationError::InvalidOutput); }
            *w = Wdl { win: a[0], draw: a[1], loss: a[2] };
        }
        for (p, x) in priors[..moves.len()].iter_mut().zip(values) { *p = x; }
        for req in requests {
            let start = req.move_offset as usize;
            if !valid(&priors[start..start + req.move_count as usize]) { return Err(EvaluationError::InvalidOutput); }
        }
        Ok(())
    }
}
