//! Stable little-endian training dataset format.
//!
//! This module is deliberately outside the search hot path. It serializes
//! `TrainingSample`/`PolicyTarget` field-by-field instead of dumping Rust
//! struct memory, so padding/layout changes cannot silently corrupt datasets.

use std::io::{Read, Write};

use crate::game::PositionKey;
use crate::mcts::{EvaluationState, NETWORK_HISTORY};
use crate::selfplay::{
    PolicyTarget, TrainingSample, TRAINING_FLAG_BOARD_POLICY_VALID,
    TRAINING_FLAG_HAS_DRAW_CLAIM, TRAINING_VALUE_UNSET,
};
use crate::{generate_moves, Move};

pub const DATASET_MAGIC: [u8; 8] = *b"RDZDATA\0";
pub const DATASET_FORMAT_VERSION: u16 = 1;
pub const DATASET_HEADER_SIZE: u16 = 64;
pub const DATASET_SAMPLE_SIZE: u16 = 168;
pub const DATASET_POLICY_SIZE: u16 = 16;
pub const MOVE_LAYOUT_VERSION: u32 = 1;
pub const NETWORK_INPUT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatasetMetadata {
    pub model_family: u64,
    pub model_version: u64,
}

impl DatasetMetadata {
    pub const NONE: Self = Self {
        model_family: 0,
        model_version: 0,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatasetHeader {
    pub sample_count: u32,
    pub policy_count: u32,
    pub payload_crc32: u32,
    pub model_family: u64,
    pub model_version: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetError {
    Io,
    CountOverflow,
    CapacityExceeded,
    InvalidMagic,
    UnsupportedVersion,
    InvalidLayout,
    ChecksumMismatch,
    InvalidSample,
}

#[derive(Clone, Copy)]
struct Crc32(u32);

impl Crc32 {
    #[inline]
    const fn new() -> Self {
        Self(0xFFFF_FFFF)
    }

    #[inline]
    fn update(&mut self, bytes: &[u8]) {
        let mut crc = self.0;
        let mut i = 0usize;
        while i < bytes.len() {
            crc ^= bytes[i] as u32;
            let mut bit = 0;
            while bit < 8 {
                let mask = 0u32.wrapping_sub(crc & 1);
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                bit += 1;
            }
            i += 1;
        }
        self.0 = crc;
    }

    #[inline]
    const fn finish(self) -> u32 {
        !self.0
    }
}

#[inline]
fn feed_u16(crc: &mut Crc32, value: u16) {
    crc.update(&value.to_le_bytes());
}
#[inline]
fn feed_u32(crc: &mut Crc32, value: u32) {
    crc.update(&value.to_le_bytes());
}
#[inline]
fn feed_u64(crc: &mut Crc32, value: u64) {
    crc.update(&value.to_le_bytes());
}
#[inline]
fn feed_u128(crc: &mut Crc32, value: u128) {
    crc.update(&value.to_le_bytes());
}
#[inline]
fn feed_f32(crc: &mut Crc32, value: f32) {
    feed_u32(crc, value.to_bits());
}

fn feed_state(crc: &mut Crc32, state: &EvaluationState) {
    let mut i = 0usize;
    while i < NETWORK_HISTORY {
        feed_u128(crc, state.history[i].0);
        i += 1;
    }
    crc.update(&[state.history_len, state.current_repetitions]);
    feed_u16(crc, state.reversible_len);
    crc.update(&[
        state.material_unchanged_plies,
        state.king_only_plies,
        state.three_vs_one_moves,
        state.big_road_chase_moves,
        state.three_vs_one_side,
        state.big_road_chaser,
    ]);
    crc.update(&state._reserved);
}

fn feed_sample(crc: &mut Crc32, sample: &TrainingSample) {
    feed_state(crc, &sample.state);
    feed_u64(crc, sample.selected.raw());
    feed_u32(crc, sample.policy_offset);
    feed_u16(crc, sample.policy_len);
    feed_u16(crc, sample.policy_flags);
    feed_u32(crc, sample.claim_visits);
    feed_f32(crc, sample.root_value);
    crc.update(&[sample.value as u8]);
    crc.update(&sample._padding);
}

fn feed_policy(crc: &mut Crc32, policy: &PolicyTarget) {
    feed_u64(crc, policy.mv.raw());
    feed_u32(crc, policy.visits);
    feed_u32(crc, policy._reserved);
}

const DATASET_VALIDATE_MOVE_CAPACITY: usize = 4096;
const KNOWN_TRAINING_FLAGS: u16 =
    TRAINING_FLAG_BOARD_POLICY_VALID | TRAINING_FLAG_HAS_DRAW_CLAIM;

/// Validate semantic invariants, not only byte layout/CRC.  The authoritative
/// move generator is deliberately reused here so dataset acceptance cannot
/// drift away from the actual Russian-draughts rules.
fn validate_samples(
    samples: &[TrainingSample],
    policies: &[PolicyTarget],
) -> Result<(), DatasetError> {
    let mut expected_policy_offset = 0usize;
    let mut legal = [Move::EMPTY; DATASET_VALIDATE_MOVE_CAPACITY];

    let mut i = 0usize;
    while i < samples.len() {
        let sample = &samples[i];
        if sample.state.history_len == 0
            || sample.state.history_len as usize > NETWORK_HISTORY
            || sample.state.three_vs_one_side > 2
            || sample.state.big_road_chaser > 2
            || sample.state._reserved != [0; 2]
            || sample._padding != [0; 3]
            || (sample.policy_flags & !KNOWN_TRAINING_FLAGS) != 0
            || !sample.root_value.is_finite()
            || !(-1.000_001..=1.000_001).contains(&sample.root_value)
            || (sample.value != -1
                && sample.value != 0
                && sample.value != 1
                && sample.value != TRAINING_VALUE_UNSET)
        {
            return Err(DatasetError::InvalidSample);
        }

        let history_len = sample.state.history_len as usize;
        let mut h = 0usize;
        while h < history_len {
            let key = sample.state.history[h];
            let pos = key.to_position();
            if !pos.is_valid() || PositionKey::from_position(pos) != key {
                return Err(DatasetError::InvalidSample);
            }
            if h != 0
                && sample.state.history[h - 1].side_to_move()
                    == sample.state.history[h].side_to_move()
            {
                return Err(DatasetError::InvalidSample);
            }
            h += 1;
        }
        while h < NETWORK_HISTORY {
            if sample.state.history[h].0 != 0 {
                return Err(DatasetError::InvalidSample);
            }
            h += 1;
        }

        let start = sample.policy_offset as usize;
        let end = start
            .checked_add(sample.policy_len as usize)
            .ok_or(DatasetError::InvalidSample)?;
        if start != expected_policy_offset || end > policies.len() {
            return Err(DatasetError::InvalidSample);
        }
        expected_policy_offset = end;

        let pos = sample.state.history[0].to_position();
        let legal_count = generate_moves(pos, &mut legal);
        if legal_count != sample.policy_len as usize {
            return Err(DatasetError::InvalidSample);
        }

        let mut board_visits = 0u32;
        let mut j = start;
        while j < end {
            let policy = policies[j];
            if policy._reserved != 0 || policy.mv == Move::EMPTY {
                return Err(DatasetError::InvalidSample);
            }
            let mut matches = 0usize;
            let mut k = 0usize;
            while k < legal_count {
                if legal[k] == policy.mv {
                    matches += 1;
                }
                k += 1;
            }
            if matches != 1 {
                return Err(DatasetError::InvalidSample);
            }
            let mut k2 = start;
            while k2 < j {
                if policies[k2].mv == policy.mv {
                    return Err(DatasetError::InvalidSample);
                }
                k2 += 1;
            }
            board_visits = board_visits.saturating_add(policy.visits);
            j += 1;
        }

        let board_flag = (sample.policy_flags & TRAINING_FLAG_BOARD_POLICY_VALID) != 0;
        let claim_flag = (sample.policy_flags & TRAINING_FLAG_HAS_DRAW_CLAIM) != 0;
        if board_flag != (board_visits != 0)
            || (sample.claim_visits != 0 && !claim_flag)
            || board_visits.saturating_add(sample.claim_visits) == 0
        {
            return Err(DatasetError::InvalidSample);
        }

        if sample.selected != Move::EMPTY {
            let mut selected_legal = false;
            let mut k = 0usize;
            while k < legal_count {
                selected_legal |= legal[k] == sample.selected;
                k += 1;
            }
            if !selected_legal {
                return Err(DatasetError::InvalidSample);
            }
        } else if !claim_flag {
            return Err(DatasetError::InvalidSample);
        }

        i += 1;
    }
    if expected_policy_offset != policies.len() {
        return Err(DatasetError::InvalidSample);
    }
    Ok(())
}

fn payload_crc(samples: &[TrainingSample], policies: &[PolicyTarget]) -> u32 {
    let mut crc = Crc32::new();
    let mut i = 0usize;
    while i < samples.len() {
        feed_sample(&mut crc, &samples[i]);
        i += 1;
    }
    i = 0;
    while i < policies.len() {
        feed_policy(&mut crc, &policies[i]);
        i += 1;
    }
    crc.finish()
}

fn make_header(
    sample_count: u32,
    policy_count: u32,
    payload_crc32: u32,
    metadata: DatasetMetadata,
) -> [u8; DATASET_HEADER_SIZE as usize] {
    let mut h = [0u8; DATASET_HEADER_SIZE as usize];
    h[0..8].copy_from_slice(&DATASET_MAGIC);
    h[8..10].copy_from_slice(&DATASET_FORMAT_VERSION.to_le_bytes());
    h[10..12].copy_from_slice(&DATASET_HEADER_SIZE.to_le_bytes());
    h[12..14].copy_from_slice(&DATASET_SAMPLE_SIZE.to_le_bytes());
    h[14..16].copy_from_slice(&DATASET_POLICY_SIZE.to_le_bytes());
    h[16..18].copy_from_slice(&(NETWORK_HISTORY as u16).to_le_bytes());
    h[18..20].copy_from_slice(&0u16.to_le_bytes());
    h[20..24].copy_from_slice(&sample_count.to_le_bytes());
    h[24..28].copy_from_slice(&policy_count.to_le_bytes());
    h[28..32].copy_from_slice(&payload_crc32.to_le_bytes());
    h[32..36].copy_from_slice(&MOVE_LAYOUT_VERSION.to_le_bytes());
    h[36..40].copy_from_slice(&NETWORK_INPUT_SCHEMA_VERSION.to_le_bytes());
    h[40..48].copy_from_slice(&metadata.model_family.to_le_bytes());
    h[48..56].copy_from_slice(&metadata.model_version.to_le_bytes());
    h
}

#[inline]
fn write_all<W: Write>(writer: &mut W, bytes: &[u8]) -> Result<(), DatasetError> {
    writer.write_all(bytes).map_err(|_| DatasetError::Io)
}

fn write_state<W: Write>(writer: &mut W, state: &EvaluationState) -> Result<(), DatasetError> {
    let mut i = 0usize;
    while i < NETWORK_HISTORY {
        write_all(writer, &state.history[i].0.to_le_bytes())?;
        i += 1;
    }
    write_all(writer, &[state.history_len, state.current_repetitions])?;
    write_all(writer, &state.reversible_len.to_le_bytes())?;
    write_all(
        writer,
        &[
            state.material_unchanged_plies,
            state.king_only_plies,
            state.three_vs_one_moves,
            state.big_road_chase_moves,
            state.three_vs_one_side,
            state.big_road_chaser,
        ],
    )?;
    write_all(writer, &state._reserved)
}

fn write_sample<W: Write>(writer: &mut W, sample: &TrainingSample) -> Result<(), DatasetError> {
    write_state(writer, &sample.state)?;
    write_all(writer, &sample.selected.raw().to_le_bytes())?;
    write_all(writer, &sample.policy_offset.to_le_bytes())?;
    write_all(writer, &sample.policy_len.to_le_bytes())?;
    write_all(writer, &sample.policy_flags.to_le_bytes())?;
    write_all(writer, &sample.claim_visits.to_le_bytes())?;
    write_all(writer, &sample.root_value.to_bits().to_le_bytes())?;
    write_all(writer, &[sample.value as u8])?;
    write_all(writer, &sample._padding)
}

fn write_policy<W: Write>(writer: &mut W, policy: &PolicyTarget) -> Result<(), DatasetError> {
    write_all(writer, &policy.mv.raw().to_le_bytes())?;
    write_all(writer, &policy.visits.to_le_bytes())?;
    write_all(writer, &policy._reserved.to_le_bytes())
}

/// Write one complete immutable training shard. The payload is traversed twice:
/// once for CRC32 and once for I/O. That avoids heap buffering and does not
/// require `Seek` from the destination.
pub fn write_dataset<W: Write>(
    writer: &mut W,
    samples: &[TrainingSample],
    policies: &[PolicyTarget],
    metadata: DatasetMetadata,
) -> Result<DatasetHeader, DatasetError> {
    validate_samples(samples, policies)?;
    let sample_count = u32::try_from(samples.len()).map_err(|_| DatasetError::CountOverflow)?;
    let policy_count = u32::try_from(policies.len()).map_err(|_| DatasetError::CountOverflow)?;
    let crc = payload_crc(samples, policies);
    let raw_header = make_header(sample_count, policy_count, crc, metadata);
    write_all(writer, &raw_header)?;

    let mut i = 0usize;
    while i < samples.len() {
        write_sample(writer, &samples[i])?;
        i += 1;
    }
    i = 0;
    while i < policies.len() {
        write_policy(writer, &policies[i])?;
        i += 1;
    }

    Ok(DatasetHeader {
        sample_count,
        policy_count,
        payload_crc32: crc,
        model_family: metadata.model_family,
        model_version: metadata.model_version,
    })
}

#[inline]
fn read_exact<R: Read>(reader: &mut R, bytes: &mut [u8]) -> Result<(), DatasetError> {
    reader.read_exact(bytes).map_err(|_| DatasetError::Io)
}

#[inline]
fn take_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}
#[inline]
fn take_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}
#[inline]
fn take_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
        bytes[at + 4],
        bytes[at + 5],
        bytes[at + 6],
        bytes[at + 7],
    ])
}

/// Additional contract for a shard containing one complete game. The generic
/// dataset reader also supports independent samples; callers importing replay
/// must use this check after read_dataset has verified each move.
pub fn validate_game_trajectory(samples: &[TrainingSample]) -> Result<(), DatasetError> {
    if samples.is_empty() || samples.iter().any(|s| !(-1..=1).contains(&s.value)
        || s.state.history_len == 0 || s.state.history_len as usize > NETWORK_HISTORY) {
        return Err(DatasetError::InvalidSample);
    }
    for pair in samples.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        if a.selected == Move::EMPTY || a.value != -b.value
            || PositionKey::from_position(crate::apply_move(a.state.position(), a.selected))
                != b.state.history[0] {
            return Err(DatasetError::InvalidSample);
        }
        let history = (a.state.history_len as usize).min(NETWORK_HISTORY - 1);
        if b.state.history_len as usize != history + 1
            || a.state.history[..history] != b.state.history[1..history + 1] {
            return Err(DatasetError::InvalidSample);
        }
    }
    if let Some(last) = samples.last() {
        if last.selected == Move::EMPTY && last.value != 0 {
            return Err(DatasetError::InvalidSample);
        }
    }
    Ok(())
}


fn parse_header(bytes: &[u8; DATASET_HEADER_SIZE as usize]) -> Result<DatasetHeader, DatasetError> {
    if &bytes[0..8] != DATASET_MAGIC.as_slice() {
        return Err(DatasetError::InvalidMagic);
    }
    if take_u16(bytes, 8) != DATASET_FORMAT_VERSION {
        return Err(DatasetError::UnsupportedVersion);
    }
    if take_u16(bytes, 10) != DATASET_HEADER_SIZE
        || take_u16(bytes, 12) != DATASET_SAMPLE_SIZE
        || take_u16(bytes, 14) != DATASET_POLICY_SIZE
        || take_u16(bytes, 16) != NETWORK_HISTORY as u16
        || take_u32(bytes, 32) != MOVE_LAYOUT_VERSION
        || take_u32(bytes, 36) != NETWORK_INPUT_SCHEMA_VERSION
    {
        return Err(DatasetError::InvalidLayout);
    }
    Ok(DatasetHeader {
        sample_count: take_u32(bytes, 20),
        policy_count: take_u32(bytes, 24),
        payload_crc32: take_u32(bytes, 28),
        model_family: take_u64(bytes, 40),
        model_version: take_u64(bytes, 48),
    })
}

fn read_state<R: Read>(reader: &mut R, crc: &mut Crc32) -> Result<EvaluationState, DatasetError> {
    let mut state = EvaluationState::EMPTY;
    let mut i = 0usize;
    while i < NETWORK_HISTORY {
        let mut b = [0u8; 16];
        read_exact(reader, &mut b)?;
        crc.update(&b);
        state.history[i] = PositionKey(u128::from_le_bytes(b));
        i += 1;
    }
    let mut b2 = [0u8; 2];
    read_exact(reader, &mut b2)?;
    crc.update(&b2);
    state.history_len = b2[0];
    state.current_repetitions = b2[1];
    read_exact(reader, &mut b2)?;
    crc.update(&b2);
    state.reversible_len = u16::from_le_bytes(b2);
    let mut b6 = [0u8; 6];
    read_exact(reader, &mut b6)?;
    crc.update(&b6);
    state.material_unchanged_plies = b6[0];
    state.king_only_plies = b6[1];
    state.three_vs_one_moves = b6[2];
    state.big_road_chase_moves = b6[3];
    state.three_vs_one_side = b6[4];
    state.big_road_chaser = b6[5];
    read_exact(reader, &mut b2)?;
    crc.update(&b2);
    state._reserved = b2;
    Ok(state)
}

fn read_sample<R: Read>(reader: &mut R, crc: &mut Crc32) -> Result<TrainingSample, DatasetError> {
    let state = read_state(reader, crc)?;
    let mut b8 = [0u8; 8];
    let mut b4 = [0u8; 4];
    let mut b2 = [0u8; 2];

    read_exact(reader, &mut b8)?;
    crc.update(&b8);
    let selected = Move::from_raw(u64::from_le_bytes(b8));

    read_exact(reader, &mut b4)?;
    crc.update(&b4);
    let policy_offset = u32::from_le_bytes(b4);
    read_exact(reader, &mut b2)?;
    crc.update(&b2);
    let policy_len = u16::from_le_bytes(b2);
    read_exact(reader, &mut b2)?;
    crc.update(&b2);
    let policy_flags = u16::from_le_bytes(b2);
    read_exact(reader, &mut b4)?;
    crc.update(&b4);
    let claim_visits = u32::from_le_bytes(b4);
    read_exact(reader, &mut b4)?;
    crc.update(&b4);
    let root_value = f32::from_bits(u32::from_le_bytes(b4));

    let mut value = [0u8; 1];
    read_exact(reader, &mut value)?;
    crc.update(&value);
    let mut padding = [0u8; 3];
    read_exact(reader, &mut padding)?;
    crc.update(&padding);

    Ok(TrainingSample {
        state,
        selected,
        policy_offset,
        policy_len,
        policy_flags,
        claim_visits,
        root_value,
        value: value[0] as i8,
        _padding: padding,
    })
}

fn read_policy<R: Read>(reader: &mut R, crc: &mut Crc32) -> Result<PolicyTarget, DatasetError> {
    let mut b8 = [0u8; 8];
    let mut b4 = [0u8; 4];
    read_exact(reader, &mut b8)?;
    crc.update(&b8);
    read_exact(reader, &mut b4)?;
    crc.update(&b4);
    let visits = u32::from_le_bytes(b4);
    read_exact(reader, &mut b4)?;
    crc.update(&b4);
    Ok(PolicyTarget {
        mv: Move::from_raw(u64::from_le_bytes(b8)),
        visits,
        _reserved: u32::from_le_bytes(b4),
    })
}

/// Read a complete shard into caller-owned arrays. No heap containers are
/// allocated by the format layer.
pub fn read_dataset<R: Read>(
    reader: &mut R,
    sample_out: &mut [TrainingSample],
    policy_out: &mut [PolicyTarget],
) -> Result<DatasetHeader, DatasetError> {
    let mut raw_header = [0u8; DATASET_HEADER_SIZE as usize];
    read_exact(reader, &mut raw_header)?;
    let header = parse_header(&raw_header)?;
    if header.sample_count as usize > sample_out.len()
        || header.policy_count as usize > policy_out.len()
    {
        return Err(DatasetError::CapacityExceeded);
    }

    let mut crc = Crc32::new();
    let mut i = 0usize;
    while i < header.sample_count as usize {
        sample_out[i] = read_sample(reader, &mut crc)?;
        i += 1;
    }
    i = 0;
    while i < header.policy_count as usize {
        policy_out[i] = read_policy(reader, &mut crc)?;
        i += 1;
    }
    if crc.finish() != header.payload_crc32 {
        return Err(DatasetError::ChecksumMismatch);
    }
    validate_samples(
        &sample_out[..header.sample_count as usize],
        &policy_out[..header.policy_count as usize],
    )?;
    Ok(header)
}
