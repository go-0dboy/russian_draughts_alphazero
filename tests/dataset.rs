use russian_draughts_engine::{
    dataset::{read_dataset, write_dataset, DatasetError, DatasetMetadata},
    generate_moves, EvaluationState, Game, Move, PolicyTarget, TrainingSample,
    TRAINING_FLAG_BOARD_POLICY_VALID,
};

fn valid_fixture() -> (TrainingSample, [PolicyTarget; 7]) {
    let game = Game::initial();
    let state = EvaluationState::from_game(&game);
    let mut moves = [Move::EMPTY; 256];
    let count = generate_moves(game.position(), &mut moves);
    assert_eq!(count, 7);
    let policies = core::array::from_fn(|i| PolicyTarget {
        mv: moves[i],
        visits: if i == 0 { 17 } else { 1 },
        _reserved: 0,
    });
    let sample = TrainingSample {
        state,
        selected: moves[0],
        policy_offset: 0,
        policy_len: count as u16,
        policy_flags: TRAINING_FLAG_BOARD_POLICY_VALID,
        claim_visits: 0,
        root_value: 0.125,
        value: 1,
        _padding: [0; 3],
    };
    (sample, policies)
}

#[test]
fn dataset_round_trip_is_layout_independent_and_checksummed() {
    let (sample, policies) = valid_fixture();
    let mut bytes = Vec::new();
    let written = write_dataset(
        &mut bytes,
        &[sample],
        &policies,
        DatasetMetadata { model_family: 11, model_version: 7 },
    )
    .unwrap();
    assert_eq!(written.sample_count, 1);
    assert_eq!(written.policy_count, 7);

    let mut sample_out = [TrainingSample::EMPTY; 1];
    let mut policy_out = [PolicyTarget::EMPTY; 7];
    let read = read_dataset(&mut bytes.as_slice(), &mut sample_out, &mut policy_out).unwrap();
    assert_eq!(read, written);
    assert_eq!(sample_out[0], sample);
    assert_eq!(policy_out, policies);

    let last = bytes.len() - 1;
    bytes[last] ^= 0x80;
    let err = read_dataset(&mut bytes.as_slice(), &mut sample_out, &mut policy_out).unwrap_err();
    assert_eq!(err, DatasetError::ChecksumMismatch);
}

#[test]
fn dataset_rejects_invalid_value_before_write() {
    let (mut sample, policies) = valid_fixture();
    sample.value = 7;
    let err = write_dataset(
        &mut Vec::new(), &[sample], &policies, DatasetMetadata::NONE,
    ).unwrap_err();
    assert_eq!(err, DatasetError::InvalidSample);
}

#[test]
fn dataset_rejects_policy_that_is_not_legal_for_current_position() {
    let (sample, mut policies) = valid_fixture();
    policies[0].mv = Move::from_raw(0xFFFF_FFFF_FFFF_FFFF);
    let err = write_dataset(
        &mut Vec::new(), &[sample], &policies, DatasetMetadata::NONE,
    ).unwrap_err();
    assert_eq!(err, DatasetError::InvalidSample);
}

#[test]
fn dataset_rejects_policy_valid_flag_without_positive_board_visits() {
    let (sample, mut policies) = valid_fixture();
    for p in &mut policies { p.visits = 0; }
    let err = write_dataset(
        &mut Vec::new(), &[sample], &policies, DatasetMetadata::NONE,
    ).unwrap_err();
    assert_eq!(err, DatasetError::InvalidSample);
}
