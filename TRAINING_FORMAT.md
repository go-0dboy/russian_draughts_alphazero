> v0.19.1 note: structural subtree reuse is removed. Every stored policy target again comes from a fresh MCTS graph for that real move. The exact neural `EvaluationCache` may persist across moves, but cached W/D/L/priors do not carry MCTS visits or Q statistics. The `.rdz` binary layout is unchanged.

> v0.19.0 note: fresh-stat subtree reuse leaves the `.rdz` layout unchanged; policy visits and root value again have ordinary current-search semantics because historical N/W is reset before every reused root.

> v0.18.0 historical note: subtree reuse does not change the `.rdz` layout; policy `visits` now explicitly mean fresh current-root delta visits when reuse is enabled, and `root_value` is the current-search delta mean.

> v0.17.0 note: lazy TT invalidation and exact paired-output inference are runtime optimizations only; `.rdz`, `.rdnn`, architecture ID 2 and training-target semantics are unchanged.

> v0.16.0 note: performance optimizations do not change `.rdz`, `.rdnn`, network architecture or training-target semantics.

> v0.14.0 note: checkpoint/replay scheduling is hardened, but `.rdz` and `.rdnn` binary formats are unchanged.

> v0.13.0 note: shared multi-game inference changes scheduling only; `.rdz` and `.rdnn` formats are unchanged.

# Russian Draughts training/model binary formats — v1

Both formats are deliberately independent of Rust ABI/padding. Every integer and `f32` is little-endian. CRC32 is IEEE/zlib CRC32 over the payload only.

## `.rdz` training shard

Header: 64 bytes.

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | `RDZDATA\0` |
| 8 | 2 | format version = 1 |
| 10 | 2 | header size = 64 |
| 12 | 2 | sample record size = 168 |
| 14 | 2 | policy record size = 16 |
| 16 | 2 | history frames = 8 |
| 18 | 2 | flags/reserved |
| 20 | 4 | sample count |
| 24 | 4 | policy record count |
| 28 | 4 | payload CRC32 |
| 32 | 4 | packed `Move` layout version = 1 |
| 36 | 4 | NN input schema version = 1 |
| 40 | 8 | producing model family |
| 48 | 8 | producing model version |
| 56 | 8 | reserved |

Payload is all 168-byte samples followed by all 16-byte sparse policy records.

### Sample record (168 bytes)

- 8 x exact `PositionKey(u128)` = 128 bytes;
- `history_len: u8`;
- `current_repetitions: u8`;
- `reversible_len: u16`;
- six rule bytes (`material`, `king_only`, `three_vs_one`, `big_road`, side codes);
- 2 reserved bytes;
- selected exact `Move(u64)`;
- `policy_offset: u32`;
- `policy_len: u16`;
- `policy_flags: u16`;
- `claim_visits: u32`;
- `root_value: f32`;
- final value `i8` (`-1/0/+1`, `2 = UNSET`);
- 3 reserved bytes.

### Policy record (16 bytes)

- exact `Move(u64)`;
- MCTS visits `u32`;
- reserved `u32`.

The board policy is sparse and lossless: no capture sequence is collapsed to a `from/to` class.

## `.rdnn` model

Header: 64 bytes, followed by the architecture-specific little-endian `f32` weights.
Current architecture ID 2 contains exactly **494,340** weights.

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | `RDZNN001` |
| 8 | 2 | format version = 1 |
| 10 | 2 | header size = 64 |
| 12 | 2 | architecture id = 2 |
| 14 | 2 | input planes = 41 |
| 16 | 2 | channels = 64 |
| 18 | 2 | residual blocks = 6 |
| 20 | 2 | value hidden = 64 |
| 22 | 2 | policy hidden = 64 |
| 24 | 2 | policy feature width = 360 |
| 26 | 2 | reserved |
| 28 | 4 | weight count = 494340 |
| 32 | 8 | model family / evaluator family |
| 40 | 8 | model version / `CacheEpoch.version` |
| 48 | 4 | weight payload CRC32 |
| 52 | 4 | NN input schema version = 1 |
| 56 | 4 | packed `Move` layout version = 1 |
| 60 | 4 | reserved |

Weight order remains exactly:

1. stem Conv2d weight, bias;
2. for each residual block: conv1 weight, bias, conv2 weight, bias;
3. value FC1 weight, bias; value FC2 weight, bias;
4. policy FC1 weight, bias; policy FC2 weight, bias.

Convolution tensors are PyTorch contiguous OIHW. Dense tensors are contiguous `[out, in]`.

Architecture ID 1 (32 channels, 4 residual blocks, 232 policy features, 103,108
weights) is the legacy v0.9-v0.14 network. v0.15+ do not reinterpret it as ID 2.
Use `python/expand_model.py` to create an architecture-2 equivalent before Rust
inference. `.rdz` input/move schemas remain version 1, so legacy replay stays usable.

## Versioning rule

Any semantic change to input encoding, packed-move meaning, record layout, or network architecture must increment the appropriate version/architecture ID. New model weights alone increment `model_version`; MCTS automatically invalidates cached evaluations/search graph when the epoch changes.


## v0.11 semantic acceptance rules

A valid CRC is necessary but no longer sufficient.  Rust accepts a shard only when every sample obeys the engine-level invariants described in `ARCHITECTURE.md`, including exact legal-move regeneration from the current position.  Python mirrors non-rule checks and rejects arbitrary positive/negative value classes outside `{-1,0,+1,UNSET}` instead of silently mapping them to win/loss.

Replay run provenance (`run_id`, `worker_id`, per-game seed and self-play settings) intentionally lives beside shards in `worker.meta` / `games.tsv` rather than in RDZ v1.  This keeps the existing binary training record contract stable while making the producer run reproducible.

## v0.12.0 compatibility note

No binary training-data or model-format field changed in v0.12.0.

- `.rdz` remains dataset format version 1.
- `MOVE_LAYOUT_VERSION` remains 1.
- `NETWORK_INPUT_SCHEMA_VERSION` remains 1.
- `.rdnn` remains model format version 1 / architecture ID 1.
- weight count remains 103,108 float32 values.

The new scalar/NEON/AVX2 CPU backends consume the same `.rdnn` bytes. Replay produced by v0.9–v0.11 remains readable and may stay inside the bounded replay window.

Trainer checkpoint files (`.pt`) are not part of the stable cross-language binary contract. v0.12 adds a best-validation checkpoint alongside the latest crash-resume checkpoint; exported `.rdnn` is taken from the best checkpoint.


## v0.15.0 architecture migration

- `.rdz` dataset format remains version 1.
- `MOVE_LAYOUT_VERSION` remains 1.
- `NETWORK_INPUT_SCHEMA_VERSION` remains 1.
- `.rdnn` file format remains version 1.
- current `.rdnn` architecture ID is 2: 64 channels, 6 residual blocks, 360 policy features, 494,340 weights.
- production self-play/search default is 800 simulations per move.
- architecture-1 models are migrated explicitly with `python/expand_model.py`; they are never silently reshaped.
