from __future__ import annotations

import argparse
from dataset_format import TrainingShard, TRAINING_FLAG_BOARD_POLICY_VALID, TRAINING_VALUE_UNSET

from project_version import print_banner

print_banner("dataset inspector")

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
args = ap.parse_args()
with TrainingShard(args.dataset) as sh:
    completed = unset = valid_policy = zero_policy = claims = 0
    max_moves = visits = 0
    for i in range(len(sh)):
        s = sh.raw_sample(i)
        completed += s.value != TRAINING_VALUE_UNSET
        unset += s.value == TRAINING_VALUE_UNSET
        valid_policy += bool(s.policy_flags & TRAINING_FLAG_BOARD_POLICY_VALID)
        zero_policy += s.policy_len == 0
        claims += s.claim_visits > 0
        max_moves = max(max_moves, s.policy_len)
        for p in sh.policies_for(s):
            visits += p.visits
    print("samples       :", sh.header.sample_count)
    print("policies      :", sh.header.policy_count)
    print("model         :", f"{sh.header.model_family:#018x}/{sh.header.model_version}")
    print("completed     :", completed)
    print("unset         :", unset)
    print("policy valid  :", valid_policy)
    print("zero move list:", zero_policy)
    print("claim samples :", claims)
    print("max moves     :", max_moves)
    print("board visits  :", visits)
