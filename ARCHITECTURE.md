# Russian Draughts Engine architecture — v0.19.2




## v0.19.2 production addition: parallel paired arena

Only `examples/nn_match.rs` changes in v0.19.2. Arena work is scheduled by complete opening pairs. `pair_workers` independent worker threads share immutable model weights and an atomic next-pair counter; every worker owns separate neural scratch buffers, MCTS arenas, TT, evaluation cache, policy arena and batched-search workspace. Both color-swapped games for one opening stay on the same worker and execute sequentially.

The opening for pair `p` remains generated from exactly `seed ^ p * 0x9E37_79B9_7F4A_7C15`, so thread scheduling does not participate in randomness. Aggregation is sorted by `pair_id`. A deterministic FNV-1a result checksum is printed specifically to verify that `pair_workers=1` and `pair_workers=N` produce the same logical arena result. The default remains `1`; no search or model semantics changed.

## v0.19.1 production invariant: no structural subtree reuse

The production AlphaZero search lifetime is intentionally simple again:

```text
real move N
  -> fresh MCTS node/edge arena statistics
  -> fresh TT graph generation
  -> same EvaluationCache / PolicyArena while evaluator CacheEpoch is unchanged
  -> exactly simulations_per_move successful simulations
  -> write ordinary current-root visits to the training target
```

Structural subtree reuse from v0.18/v0.19 is rejected. On the target Android run, an
identical-seed 20-game A/B changed a game result/path under retained-tree reuse and
triggered three capacity fallbacks. It also did not reduce NN evaluations. Therefore
keeping child `NodeId` links across real moves is no longer part of the production
search contract. Two review findings reinforce that decision:

1. retained-tree capacity fallback restored graph/RNG state but not the evaluation
   cache/policy arena populated by the failed attempt, so the retry was not a complete
   transactional rollback for batched scheduling;
2. after TT generation invalidation, direct retained child `NodeId`s could remain
   reachable while a different path recreated the same `SearchKey` under a new NodeId,
   breaking the normal transposition-graph uniqueness assumption.

This removes the special retained-tree state (`RootVisitBaseline`, `root_hint`,
`NODE_RETAINED_EVAL`, retained `network_value`, subtree preparation and fallback
rollback). `MctsNode` is again 16 bytes.

Cross-root reuse is exclusively through the exact evaluation cache. This is safe
because cache probes verify the full history-sensitive `SearchKey`, while MCTS N/W/Q
statistics and TT NodeIds are rebuilt for each real move. Evaluator/adjudicator epoch
changes still invalidate the coupled semantic state as before.

Self-play records diagnostic counters separately from training semantics. These
counters must never affect PUCT, action sampling or dataset contents.

## Historical v0.19.0 fresh-stat retained-subtree experiment (rejected)


### Historical design details

v0.19 separates immutable evaluation work from mutable MCTS statistics. The selected
child can remain a stable arena root, but before the next real move search all retained
`N/W` counters are reset. Historical visits and Q values therefore cannot influence
current PUCT.

Each `MctsNode` now stores `network_value: f32`, the raw neural `win-loss` value used
when the node was expanded. For an expanded non-terminal node retained across a real
move, `NODE_EXPANDED` becomes `NODE_RETAINED_EVAL`; action records, pure priors and
child NodeIds remain in place while node/edge `visits` and `value_sum` become zero.
On the first current-search visit, the node is reactivated, its saved raw value is
backed up once, and it becomes normally expanded. Draw-claim edges are inspected so
the same `max(value, 0)` claim bound used by ordinary expansion is preserved.

The invariant is equivalent to a fresh leaf expansion with evaluation already known:

```text
retained structure  = reusable
retained NN value   = reusable
retained NN priors  = reusable
retained child links= reusable
retained N/W/Q      = forbidden; reset to zero
```

The TT generation is advanced during reuse preparation. This prevents an unreachable
old NodeId from being rediscovered through a stale TT entry. Existing child links in
the selected graph remain usable. New transpositions are rebuilt in the current TT
generation as search proceeds. The global `EvaluationCache` remains independent and
continues to provide exact SearchKey-based hits.

A deterministic self-play regression compares two plies with reuse on/off and requires
identical `TrainingSample` and `PolicyTarget` arrays. Both roots therefore have normal
fresh-search policy mass (for a 16-simulation unexpanded/reactivated root, 15 root-edge
visits). Capacity fallback remains transactional and restores the noise RNG before a
fresh retry.

`MctsNode` grows from 16 to 20 bytes. At the production 32,768-node arena this costs
128 KiB and removes the need to approximate a raw network value from contaminated MCTS
`value_sum`.

## v0.18.0 statistical-reuse experiment (historical)

The search graph is now allowed to outlive a real played move during self-play.
The change is constrained by four invariants.

1. **Exact root identity.** The next root hint is the `child: NodeId` from the
   exact selected board-move edge. SearchKey still includes ordered NN history,
   repetition state and draw-rule context. A semantic evaluator/adjudicator epoch
   reset invalidates the whole graph before a hint can be used.
2. **Fresh policy accounting.** `RootVisitBaseline` snapshots root node visits,
   value sum and every root-edge visit counter before the current search. Dataset
   visits are `after - before`; temperature sampling uses the same deltas. Old
   visits therefore influence PUCT but never inflate the new training target.
3. **Fresh root noise.** Dirichlet noise is reconstructed for each current root
   and is applied only during new simulations. Stored edge priors remain pure NN
   priors. A capacity fallback restores the pre-attempt noise RNG state before
   rerunning the move on a fresh graph.
4. **No partial publication.** Fixed-arena exhaustion during a retained-tree
   search discards the partial attempt, clears the graph using the existing lazy
   TT generation mechanism, and repeats the complete search budget. If a fresh
   retry itself cannot fit, self-play reports the existing incomplete-search
   error rather than emitting a shard.

### Why delta visits are required

A child may already contain visits accumulated while it was below the previous
root. Reusing those totals directly as the next policy target would mix two
search contexts and would make target mass depend on how often the position was
visited one ply earlier. Instead:

```text
baseline[i] = root_edge[i].visits before the new search
fresh[i]    = root_edge[i].visits after search - baseline[i]
```

The configured `simulations_per_move` remains the number of **new simulations**.
A fresh, previously unexpanded root normally has one fewer root-edge visit than
simulations because the first simulation expands the root. An already expanded
reused root can place all new simulations through root edges. This is expected
and is explicitly tested.

### Arena lifetime

v0.18 retains the existing stable-index arena rather than attempting in-place
graph compaction. This makes NodeId/edge references and TT transpositions simple
and safe, at the cost of keeping unreachable old branches until a fallback
reset. `fallback_resets` measures how often that tradeoff is paid. A future
compaction release may copy only the reachable selected subtree, but must first
prove exact child/TT remapping under cycles and transpositions.


## v0.17.0 performance invariants

v0.17 itself was semantics-preserving and used a fresh graph for each real move.
v0.18 builds subtree reuse on top of that implementation; the v0.17 invariants
below still describe the fresh-tree baseline and NN structural shortcuts.

### TT generation is now graph validity

`TtEntry::generation` is no longer merely a replacement-age hint. It is the
MCTS graph validity epoch. `find()`/`find_and_touch()` require equality with the
current epoch; `insert()` treats every older entry as an empty way. Therefore
`reset_search_graph()` can clear node/edge cursors and increment the epoch
instead of memset-clearing roughly 16k four-way buckets in production
self-play. Epoch wrap performs a physical TT clear before returning to epoch 1.

This change does **not** apply to `EvaluationCache`: NN evaluations and policy
handles intentionally survive a played move while evaluator/adjudicator epochs
remain compatible.

### Convolution structural modes

All kernels retain the SoA tensor layout `[channel][cell][batch lane]`. Border
checks use compile-time fixed ranges for the 3×3/8×8 geometry.

A loaded model may additionally satisfy the paired-output invariant. For every
active convolution and even output channel `c`, the complete weight row and bias
for `c` must equal those for `c+1`. The stem establishes paired features; each
paired residual convolution preserves them; an exact identity residual block
also preserves them. Only when this inductive invariant holds for the whole
active trunk does `CpuNetwork` use output-channel step 2. After each convolution
the computed even feature map is copied to the odd partner before any later
layer can observe it. Heads remain unchanged.

The detector is deliberately exact (`f32 == f32`) rather than tolerance-based.
Normal trained 64×6 models therefore use the general path. A diagnostic switch
can disable paired-output compression to compare the optimized path with the
full network using the same loaded weights.

### Later extension

v0.18 adds subtree reuse as a separate release and keeps the 800-**new**-simulation
contract. It solves target ambiguity with explicit root visit baselines rather
than folding historical visits into policy labels.



## v0.16.0 performance invariants

v0.16 changes execution cost only. Search state identity, history-sensitive
`SearchKey`, PUCT equations, move representation, rules, evaluator inputs and
training-target meaning remain unchanged.

### Man capture root prefilter

The compact-board geometry has four two-rank capture displacements (`+9`, `+7`,
`-7`, `-9`). Source-file/rank masks plus shifted `enemy` and `empty` bitboards
produce a root candidate mask for ordinary men in constant board-wide work.
`capture_dfs()` runs only for candidate men. This is only a root-entry filter:
continuation geometry is still generated by the existing `MAN_JUMP` DFS, so
promotion, captured-piece blockers, duplicate final states and full Russian
capture semantics stay in one implementation.

### Perft workspace ownership

Canonical `perft()` owns `depth` move arrays and recursively splits that mutable
scratch slice, giving each recursion level a disjoint caller-owned 256-move
buffer. This eliminates repeated array initialization while retaining safe Rust
and the exact same canonical move counting. The design is deliberately not
shared with MCTS because MCTS already has independent fixed scratch storage.

### Identity residual blocks

`CpuNetwork` stores a six-element identity mask computed once from loaded model
weights. A residual block qualifies only when `conv2.weight` and `conv2.bias`
are exactly zero. In the current ReLU residual architecture this makes the
block's residual branch exactly zero and the block output equal to its
nonnegative input.

The trunk processes residual blocks in pairs so two consecutive identities can
be skipped without copying the 64×8×8 feature map. A single identity within a
pair uses one feature-buffer copy to preserve the established A/C buffer
alternation. Arbitrary trained blocks follow the normal convolution path.

This optimization is model-state dependent rather than architecture dependent:
the expanded v3 model begins with two trailing identity blocks; after training,
nonzero second-convolution weights automatically reactivate them. The model file
format and architecture ID do not change.

### Deferred work

Lazy TT invalidation and MCTS subtree reuse are intentionally not part of
v0.16. Lazy TT changes cache-lifetime behavior and subtree reuse changes the
relationship between historical visits and a new root policy target. They must
be evaluated separately from these semantics-preserving optimizations.


## v0.14.0 reliability invariants

The optimization boundary remains unchanged: MCTS graphs are private to a game;
only evaluator requests may share a CPU inference service.  v0.14 strengthens
five invariants before larger multi-generation training runs.

1. **Training-run lineage.** A checkpoint is identified by `run_id`, target
   model version, epoch and kind (`latest`/`best`).  Latest checkpoints embed
   the authoritative best model state for that run.  A filesystem path is no
   longer sufficient evidence that a best checkpoint belongs to the run.
2. **Exact resume.** Immutable replay identity, stable train membership and
   stable validation membership are recorded in checkpoints.  `--resume`
   requires exact equality and therefore cannot silently expose validation games
   to the resumed optimizer.
3. **Stable split.** A shard's train/validation membership is derived from a
   stable hash of logical game identity and immutable shard metadata.  Appending
   unrelated replay does not change earlier membership.
4. **Bounded resources.** Training validates replay once, then opens immutable
   shards through an LRU mmap/FD cache.  Open descriptors are O(cache size), not
   O(number of games).
5. **Inference liveness.** Shared evaluator shutdown and unexpected service
   death are observable errors.  No public client call is allowed to wait
   forever after the service has become unavailable.

### Shared inference scheduling

The coalescing window is deadline-based.  Wakeups caused by another client do
not prematurely end it.  Batch construction starts from a rotating client slot
and takes at most one request per client per pass, then repeats round-robin
until batch capacity is reached.  This prevents persistent slot-0 preference.

`SharedInferenceStats` records backend batch histogram, aggregate request wait
and backend compute time.  These metrics are intended to distinguish SIMD lane
occupancy from queueing/CPU contention when selecting `workers x services`.

### Replay benchmark identity

`nn_selfplay_shared` allocates logical game IDs at run scope.  The random seed
is a function of `base_seed` and logical game ID only.  Worker assignment is an
execution detail and is not part of game identity, allowing topology benchmarks
to execute the same positions/games under different scheduling layouts.

### SIMD dispatch

The network/model format stays identical.  Convolution dispatch occurs once at
the convolution boundary.  Specialized NEON/AVX2 convolution bodies keep the
same accumulation order as v0.13 while removing repeated runtime backend
selection from the innermost convolution path.  AVX2 uses scalar for a single
active lane; NEON retains SIMD at one lane based on measured target behavior.
All optimized paths remain subject to scalar-conformance tests.



## v0.13.0 shared-inference architecture

The mathematical evaluator contract remains `BatchEvaluator`; v0.13 adds a
scheduler *outside* MCTS rather than teaching one search graph about other
games. Each game therefore owns independent search state. `SharedInferenceClient`
implements the same evaluator trait and copies the already-fixed
`BatchEvaluationRequest + Move(u64)` payload into one of eight service slots.

The service thread coalesces outstanding requests across slots into at most
eight position lanes, remaps each request's legal-move range, invokes the same
`CpuNetwork`, then scatters W/D/L and exact legal-move priors back to the owning
slot. No board state, TT entry, edge visit or random stream crosses between
self-play games. Consequently this optimization cannot alter the definition of
an MCTS simulation or training target; only NN scheduling changes.

A deployment may use several services. With `S` services and `W` game workers,
workers are striped across services. This permits a controlled tradeoff between
SIMD fill and CPU-core parallelism. The architecture intentionally keeps the
independent-process v0.12 launcher as a baseline because CPU topology, thermal
limits and memory bandwidth decide which arrangement is fastest.

The service uses fixed-capacity request/move/result slots. Synchronization uses
`Mutex + Condvar`; there is no lock inside a game's MCTS arena. The queue's
coalescing delay is bounded/configurable and omitted when eight requests are
already pending.

The residual CNN also fuses the final residual-add/ReLU post-op with the second
convolution's output pass. This is a memory-traffic optimization only; network
layout and weight order remain unchanged.

The policy head also caches `bias + global-trunk contribution` once per hidden
neuron and batch lane. That term is state-dependent but move-independent; v0.12
recomputed it for every legal move. Source/destination/capture/meta terms are
still evaluated per exact `Move(u64)`.



## v0.12.2 release/update architecture

The engine now has one installation identity independent of release ZIP names.
The working path is `~/projects/russian_draughts_engine`; semantic versioning is
metadata, not part of the directory name. `Cargo.toml` is the only version
source. Rust receives the value at compile time through `env!("CARGO_PKG_VERSION")`
and Python tools parse the same package metadata. This prevents stale hard-coded
version banners.

The updater deliberately separates **release-managed code** from **persistent
state**. `.release-manifest` lists only source/tests/examples/Python/docs and the
updater itself. `models/`, `replay/`, `target/`, `.git/`, `.updates/` and unknown
user files are outside that ownership boundary. An update moves the old managed
source into `.updates/backup-*`, installs the new managed source, validates the
installed Cargo version, and leaves persistent state in place. Failure before
commit restores the previous managed source. `--rollback` swaps back to the most
recent source backup.

This is intentionally not a package-manager replacement: after every update,
`cargo test --release` remains the correctness gate before long self-play or
training runs.

The search core is frozen for this release.  The changes below are deliberately outside move-generation/MCTS semantics.

## Replay identity and immutability

A generated game is identified by `(run_id, worker_id, game_id)`.  `worker.meta` is an immutable execution contract for that worker; resuming with different model/budget/seed settings is rejected.  A deterministic per-game seed makes each attempted game reproducible.

Published `.rdz` files are immutable.  The producer writes/syncs a hidden temporary file and publishes it with a same-directory atomic rename after an existence check. Under the single-active-writer-per-worker contract, an existing final shard is never replaced.  A crash before publication may leave a hidden temp file but cannot leave a partial final shard.

`games.tsv` records every attempted game, including MaxPlies, adjudication requirement, search/evaluation failures and shard-write failures.  Only completed games with actual outcomes are published as training shards.  This is intentional: unresolved games are neither fabricated as draws nor silently ignored statistically.

## Dataset trust boundary

CRC32 answers only "did these bytes change?".  `dataset.rs` now treats the replay boundary as untrusted and performs semantic validation with the engine's real rules.  Legal policy moves are regenerated from `history[0]` and compared as exact `Move(u64)` values, which simultaneously verifies source/destination, capture mask and all cached move metadata.

Python validates schema/history/value/flags/visit totals and internal packed-move metadata.  It does not contain a second Russian-draughts move generator; duplicating rules across languages would create a more dangerous consistency problem than it solves.

## Replay window and statistical separation

Training samples are indexed globally across a bounded set of immutable game shards.  Shuffling occurs at sample level across games, but train/validation assignment occurs at **shard/game level**.  Consecutive positions from the same game therefore cannot be split across train and validation.

Replay selection supports:

- latest-N shard window;
- minimum source-model version;
- exact source model versions and shard CRCs recorded in checkpoints.

This is the first reproducible replay policy.  More sophisticated age weighting/reservoir policies may be evaluated later, but are not introduced before several generations establish a baseline.

## Optimizer state

Exported `.rdnn` remains the inference artifact and contains weights only.  Trainer `.pt` checkpoint is the training-state artifact and contains model weights, AdamW state, epoch, parent/target versions and replay provenance.  `--continue-checkpoint` explicitly carries optimizer state into the next generation; `--init-rdnn` intentionally starts a fresh optimizer.

## Strength measurement

Arena openings remain paired with swapped colors.  The command records the seed and reports W/D/L plus an approximate 95% confidence interval over *paired opening scores*.  This interval is descriptive, especially for small N; it is not an automatic promotion rule.

---

# Russian Draughts Engine — Architecture

## 0. v0.11.1 iterative AlphaZero lifecycle

The model-facing network/dataset schema introduced in v0.9.0 remains unchanged. v0.10.0 adds lifecycle tooling around that frozen contract.

### 0.1 Model lineage

Training should normally start from the current production `.rdnn`, not from a fresh random initialization. `python/model_io.py` is the single reference implementation for round-tripping the exact Rust binary model layout into/out of PyTorch. A newly exported version must have `model_version > parent_model_version`; this matches the Rust `CacheEpoch` invalidation contract.

### 0.2 Replay is a set of immutable shards

Each self-play game is written as its own CRC-protected `.rdz`. The trainer can consume multiple shards and deliberately permits multiple source model versions of the same model family, so a bounded replay window can later mix recent generations without rewriting files.

### 0.3 Arena protocol

`examples/nn_match.rs` compares two models with deterministic PUCT (no root noise). Each generated opening is replayed twice with model colors swapped. The tool reports A wins / draws / B wins / aborted games and does not hard-code a promotion threshold. Search-resource exhaustion or an ending requiring an unavailable adjudicator is an *aborted* game, never a draw.

Since v0.19.2 the arena may execute multiple *opening pairs* concurrently. The unit of scheduling is the whole pair, not an individual game. A worker owns both neural evaluators and all mutable MCTS/TT/cache/workspace state used for that pair and plays the two color-swapped games sequentially. Model weight slices are immutable and shared. Pair ids are distributed with an `AtomicU32`; the opening seed remains a pure function of `(global_seed, pair_id)`, so worker scheduling cannot change opening generation. Final aggregation is sorted by `pair_id`, and a deterministic result checksum is printed to make `1 worker` versus `N workers` reproducibility easy to verify. The optional final CLI argument is `pair_workers` and defaults to `1`.

### 0.4 Dependency separation

`dataset_format.py` validates headers, CRC and raw records using Python stdlib only. `torch_dataset.py` owns NumPy/Torch tensorization. Dataset inspection therefore does not require PyTorch; training does.

Version: 0.10.0

This document is the source of truth for the core/search architecture. The project goal is not a teaching implementation: it is a compact, high-throughput Russian-draughts core suitable for MCTS/AlphaZero self-play.



## 0. v0.9.0 neural/data architecture

`v0.9.0` freezes the first model-facing contract. Move generation, `Move(u64)`, game rules, TT identity and PUCT semantics remain unchanged.

### Dataset identity

Training shards use a stable explicit little-endian binary format (`RDZDATA\0`, format v1). Rust struct memory is never dumped directly. The header records sample/policy counts, model family/version, move-layout version, NN-input schema version and CRC32. Each sample serializes the complete `EvaluationState`, exact selected `Move(u64)`, sparse policy range, draw-claim metadata, root value and final `-1/0/+1` target. Policy records are exact `Move(u64) + visits`.

### NN input v1

The network input is 41 planes of 8x8 floats:

- 8 history frames x 4 piece planes = 32 planes (`self men`, `self kings`, `opponent men`, `opponent kings`);
- 1 playable-square mask plane;
- 8 broadcast scalar planes: current repetition count, reversible-window length, material-unchanged counter, king-only counter, 3-vs-1 counter, big-road counter, relative 3-vs-1 side, relative big-road chaser.

The current side is canonicalized: Black positions are rotated 180 degrees and colors are expressed as `self/opponent`. All eight historical frames are interpreted relative to the *current* side. This is a model transformation only; engine/search identity remains exact and color-sensitive.

### Network v1

The bootstrap architecture intentionally uses exact generated legal moves rather than a fixed 1024 `from/to` policy:

```text
41x8x8
  -> Conv3x3 32 + ReLU
  -> 4 residual blocks (Conv3x3 32, ReLU, Conv3x3 32, residual + ReLU)
  -> trunk 32x8x8

Value: playable-square global average -> FC 64 -> FC 3 -> W/D/L softmax

Policy for each legal Move(u64):
  global trunk 32
  source-square trunk 32
  destination-square trunk 32
  mean trunk over exact captured mask 32
  source one-hot 32
  destination one-hot 32
  exact canonical captured-mask bits 32
  move metadata 8
  = 232 features -> FC 64 -> scalar logit
  -> softmax only across legal board moves of that state
```

This makes two full Russian capture moves distinguishable even when they share `from/to`. The current model has 103,108 float32 weights. No BatchNorm is used, keeping training/export/reference inference deterministic and compact.

### Rust inference

`CpuNetwork` is caller-weight-backed and implements `BatchEvaluator`. It owns fixed work arrays but allocates no `Vec`/map in `src`. It is a reference backend for correctness and ARM/desktop bring-up; its scalar convolution loops are not claimed to be the final performance backend. The `.rdnn` header carries `model_family/model_version`, which feeds the existing `CacheEpoch` invalidation logic.

### Cross-language conformance

The repository contains a deterministic `bootstrap_v1.rdnn`. PyTorch expected output on the initial position is recorded in a Rust integration test. Therefore one test checks, end-to-end, state encoding, weight ordering, convolution/dense semantics, move features, W/D/L softmax and legal-move policy softmax across Python and Rust.

### Training loss v1

The Python trainer uses:

- categorical cross-entropy for W/D/L (`+1 -> win`, `0 -> draw`, `-1 -> loss`);
- cross-entropy against normalized MCTS visit counts for board moves only when `TRAINING_FLAG_BOARD_POLICY_VALID` is set;
- virtual draw-claim visits remain separate and are not folded into a fake board move. A dedicated claim head may be added later without changing the v1 board-move records.

Technical `TRAINING_VALUE_UNSET` samples are filtered until an actual game result exists.


## 0. v0.8.2 correctness correction before neural backend

Two reproducible issues found by external review are fixed before any real model is attached.

1. **NN input identity is now part of TT/evaluation-cache identity.** `EvaluationState` exposes the last eight exact positions in chronological reverse order plus repetition/rule scalars. The previous `SearchKey` contained the current board, rule counters and an order-independent reversible-history fingerprint, so two legal move orders could reach the same board/SearchKey while presenting different neural inputs. `SearchKey` now contains an additional order-sensitive 128-bit `network_context` fingerprint for the ordered recent-history/model context; the existing repetition/rule fields carry the remaining evaluator-visible scalars. Both TT and evaluation-cache verification use it, and `search_hash` mixes it into bucket addressing. A regression fixture uses `a3-b4, h6-g5, c3-d4` versus `c3-d4, h6-g5, a3-b4`: the final board/rule context is equal but the NN history and search identity must differ. The synchronous and batched paths are both tested with an evaluator whose value depends on the previous position.

2. **Self-play can no longer emit an all-zero board policy as a trainable target.** `simulations_per_move` must be at least 2. `SelfPlayBuffer::append_root()` independently rejects a root with zero total action visits. `TrainingSample::policy_flags` contains an explicit `TRAINING_FLAG_BOARD_POLICY_VALID` mask; if all search mass belongs to virtual draw-claim actions, the sample may still carry a value target but a trainer must skip the board-policy loss. `TRAINING_FLAG_HAS_DRAW_CLAIM` records that claim actions existed, while their visits stay separate from ordinary `Move(u64)` targets.

Batch robustness is also expanded: regressions cover a backend failure on the second batch, one invalid element inside an otherwise returned batch, and edge-arena exhaustion while a batch is being finalized. Pending virtual visits / `NODE_EVALUATING` flags must always be removed.

`tables.rs` and move-generation semantics are unchanged.

## 0. v0.8.1 compile correction

`v0.8.1` changes no algorithm or data layout. In the batched-search loop, the comparison after a cast is written as `stats.simulations + (pending_count as u32) < simulations`. The parentheses are required to prevent Rust from parsing `<` as the start of generic arguments. This is a compile-only correction to `v0.8.0`.

## 1. Non-negotiable constraints

1. Legal-move generation is bitboard/table driven and stays independent from search.
2. A complete move is exactly one `u64`.
3. The hot core does not use `HashMap`, `BTreeMap`, linked lists or per-node heap allocation.
4. Move lists, TT buckets, MCTS nodes and MCTS edges use caller-owned contiguous arrays/slices.
5. Search uses integer IDs (`u32`) rather than pointers between nodes/edges.
6. Hashes are accelerators, never the sole source of correctness where an exact representation is available.
7. Russian-draughts draw/repetition state is part of search-state identity; equal board placement alone is not always an equal search state.
8. The frozen move generator is not to be rewritten while implementing MCTS unless a reproducible correctness or performance defect is demonstrated.

## 2. Board representation

`Position` contains:

```text
white        u32
black        u32
kings        u32
side_to_move Side
```

Only the 32 playable squares are indexed. `white & black == 0`; `kings` is a subset of occupied squares.

This representation is copied cheaply during search and makes occupancy, side pieces and king masks single-word operations.

## 3. Move generation

The generator is the frozen v0.3.1 design:

- men: precomputed quiet/jump tables;
- flying kings: multiplication-magic attack lookup;
- mandatory capture;
- men capture in both directions;
- immediate promotion during a capture sequence;
- captured pieces remain blockers until the complete capture ends;
- complete capture DFS writes only terminal legal moves;
- no heap allocation in generation;
- caller provides the output array;
- geometrically distinct capture paths that create exactly the same child state are canonicalized into one search move.

Confirmed canonical start-position perft:

```text
depth 0:          1
depth 1:          7
depth 2:         49
depth 3:        302
depth 4:      1 469
depth 5:      7 482
depth 6:     37 986
depth 7:    190 146
depth 8:    929 901
depth 9:  4 570 631
depth10: 22 449 922
```

Measured on the user's Android/Termux device before v0.5.0: roughly 16 million canonical perft nodes/s at depth 10.

## 4. `Move(u64)` layout

All 64 bits are used:

```text
63          54 53    50 49    46 45 44 43 42 41      37 36      32 31                 0
+-------------+--------+--------+--+--+--+--+--+----------+----------+--------------------+
| order_key10 | capK 4 | capN 4 | C| E| K| P|  from 5    |   to 5   | captured bitboard  |
+-------------+--------+--------+--+--+--+--+--+----------+----------+--------------------+
```

The denormalized metadata is intentional. It consumes otherwise unused bits and removes repeated popcount/position inspection from MCTS hot paths. Measured metadata access was about 1.64x faster than recomputing it on the Android benchmark.

`from/to` bits also form `from * 32 + to` directly for a coarse 1024-way policy index.

## 5. Exact position identity vs Zobrist hash

Two identities coexist because they solve different problems.

### `PositionKey(u128)`

Exact board identity:

```text
bits 0..31    white
bits 32..63   black
bits 64..95   kings
bit 96        side to move
```

This is collision-free for valid engine positions and remains the authoritative key for exact board equality and repetition history.

### `ZobristHash(u64)`

Fast address/signature for search tables. Four piece classes have deterministic random keys:

```text
white man
white king
black man
black king
```

plus a side-to-move key.

The hash is maintained incrementally in `Game`.

Quiet move cost is conceptually:

```text
hash ^= source-piece key
hash ^= destination-piece key
hash ^= side key
```

A capture adds one XOR for every captured piece. Promotion naturally changes the destination piece class.

A test must always verify that incremental update equals full recomputation over long legal move sequences.

Zobrist equality alone is never accepted as proof that two search states are the same.

## 6. Repetition context

A board-only transposition key is insufficient in Russian draughts because identical piece placement can occur under different repetition/draw histories.

`GameHistory` therefore keeps the exact fixed array:

```text
[PositionKey; MAX_GAME_PLIES + 1]
```

This array remains the source of truth for threefold-repetition decisions.

For TT comparison, maintaining and comparing the complete history array per probe would be too expensive. Therefore the current reversible window additionally maintains a 128-bit fingerprint, represented as two independent 64-bit additive components over exact `PositionKey` values.

Properties:

- update is O(1) after a quiet king move;
- reset is O(1) after an irreversible move;
- multiplicity is represented;
- order is intentionally ignored, because future repetition availability depends on occurrence counts, not the chronological order of equivalent reversible positions;
- the exact history array still decides actual repetition claims;
- the 128-bit fingerprint is only a search-cache verification accelerator and has a theoretical collision probability.

A fully collision-free representation of an arbitrary repetition multiset would require storing/comparing the entire relevant history or a canonical exact structure; that cost is deliberately not paid on every TT probe. Search correctness for an actual game result continues to use exact `GameHistory`.

## 7. `SearchKey` — complete TT/evaluation verification state

`SearchKey` is seven contiguous `u64` values (56 bytes):

```text
position_lo
position_hi
repetition_lo
repetition_hi
network_lo
network_hi
rule_state
```

The new `network_lo/network_hi` pair is an **order-sensitive 128-bit fingerprint of the recent neural history context**: the last eight exact `PositionKey` values in evaluator order plus history/reversible metadata and rule state. The separate multiplicity-sensitive repetition fingerprint carries repetition-count information, so the full `SearchKey` collectively covers every `EvaluationState` input without adding an extra hot-path history scan. The repetition fingerprint remains separate and order-independent because it serves game-rule/transposition history semantics, not the model input.

This distinction is mandatory: two move orders can reach the same current board and the same reversible repetition context while exposing different previous-position planes to the network. Such states must not share an expanded TT node or cached NN priors/value.

Using `u64` words instead of embedded `u128` members avoids extra 16-byte alignment. The key grows deliberately from 40 to 56 bytes to restore cache correctness without storing all eight 128-bit positions in every TT entry. The network context has a theoretical 128-bit fingerprint collision probability; current board identity remains exact and actual repetition adjudication remains exact through `GameHistory`.

`rule_state` packs the draw counters and reversible-window length.

The 64-bit `search_hash` used for bucket selection combines:

```text
incremental Zobrist position hash
rule_state
128-bit repetition fingerprint
128-bit ordered network-context fingerprint
```

The table first selects a bucket with the 64-bit hash, then verifies the full 56-byte `SearchKey` before returning a hit. Hot MCTS code obtains `(SearchKey, search_hash)` through `Game::search_identity()` so the ordered eight-position context is computed only once per probe.

## 8. Transposition table

The TT is fixed-capacity and four-way set-associative.

```text
search_hash
    |
    v
bucket[index]
    +-- way 0
    +-- way 1
    +-- way 2
    +-- way 3
```

There is no `HashMap` and no allocation in `TranspositionTable` itself. The caller supplies a power-of-two array/slice of `TtBucket`.

Each entry stores:

```text
search_hash  u64
SearchKey    56 bytes
node_id      u32
generation   u16
priority     u16
```

`node_id` points into the fixed MCTS node arena.

Replacement policy:

1. exact key match -> update existing entry;
2. empty way -> use it;
3. otherwise prefer the oldest generation;
4. within equal age, replace the lowest-priority entry.

The four-way design reduces destructive collisions compared with direct-mapped storage while preserving compact sequential bucket scans.

Generation is advanced between searches/root moves so stale entries naturally become replacement candidates without clearing the whole table.

## 9. Neural-network evaluation cache

Network inference will be orders of magnitude more expensive than legal move generation. Therefore a separate fixed four-way cache exists for future NN results.

The entry stores:

```text
search_hash
SearchKey
W / D / L values
policy_slot
```

`policy_slot` is a `u32` handle into a future fixed policy arena. The large policy vector is deliberately not embedded in each hash bucket.

Why a separate cache instead of overloading TT:

- MCTS node lifetime and NN evaluation lifetime differ;
- a node may be evicted/rebuilt while an evaluation remains useful;
- self-play/root movement can reuse evaluations across searches;
- table replacement strategies can evolve independently.

The initial cache is keyed by full `SearchKey` for correctness. If the final neural-network input is proven to depend only on board placement, a board-only evaluation key can later be introduced as an explicit, measured optimization rather than an assumption.

## 10. MCTS arenas

MCTS memory is fixed contiguous storage:

```text
MctsNode[]
MctsEdge[]
```

IDs:

```text
NodeId = u32
EdgeId = u32
```

No node owns a heap list of children.

### Node

Stores the contiguous edge range and node-level statistics/status:

```text
first_edge
edge_count
flags
visits
value_sum
```

### Edge

Stores action-specific PUCT state:

```text
Move u64
child NodeId
visits
value_sum
prior
```

All actions of a node occupy one contiguous edge range. This is important because PUCT repeatedly scans all legal actions and sequential memory is cache-friendly.

The arena only allocates monotonically by index. When capacity is reached it returns an explicit error; there is no hidden growth.


## 10.1 Memory sizing

Current expected 64-bit target layouts are locked by tests:

```text
SearchKey          56 bytes
TtEntry            72 bytes
TtBucket (4-way)  288 bytes
EvaluationPayload  16 bytes
EvalEntry           88 bytes
EvalBucket (4-way) 352 bytes
MctsNode            16 bytes
MctsEdge            24 bytes
```

Examples of TT backing-array cost:

```text
16 384 TT buckets  ~= 4.5 MiB
65 536 TT buckets  ~= 18.0 MiB
262 144 TT buckets ~= 72.0 MiB
```

Capacity is an application/runtime choice; it is not hidden inside the core. This allows a phone, desktop and training worker to use the same engine with different memory budgets.

## 11. TT + MCTS interaction

Expansion flow is:

```text
Game/SearchKey
      |
      v
search_hash
      |
      v
4-way TT probe
   /       \
 hit       miss
  |          |
NodeId    allocate NodeId
  |          |
  +-----+----+
        |
        v
expanded? -- no --> terminal check / NN cache / NN inference / move generation
        |
       yes
        |
        v
scan contiguous Edge[] with PUCT
```

A TT hit on an already-expanded node avoids both repeated move generation and repeated neural evaluation. Active TT and evaluation-cache hits are refreshed into the current generation (`find_and_touch`) so hot entries are not treated as stale replacement victims.

## 12. Cycles and repetitions in a transposition graph

Once transpositions are enabled, MCTS is a graph, not a pure tree. A legal sequence can return to a previously seen node. Therefore the future traversal must maintain a small path-local node/state stack and detect a node already present on the current simulation path.

The engine must never recursively follow a TT edge forever.

Repetition adjudication remains based on the `Game` state carried by the simulation. Shared node statistics do not replace rule-state tracking.



## 12.1 PUCT implementation

`v0.6.0` turns the arena/TT foundation into an executable search.

For edge `a` at node `s` selection uses:

```text
Q(s,a) + cpuct * P(s,a) * sqrt(N(s)+1) / (1 + N(s,a))
```

where:

- `Q` is `edge.value_sum / edge.visits` and is always stored from the parent node player's perspective;
- `P` is the normalized evaluator prior copied into the edge at expansion;
- `N(s)` is node visits;
- `N(s,a)` is edge visits.

The evaluator boundary receives the exact generated legal `Move[]` and returns one prior per full move. The engine deliberately does not use the 10-bit `from_to_key` as a unique neural action identity because different legal Russian capture sequences can share source/destination while producing different captured masks.

Leaf W/D/L is normalized and converted to scalar `V = W - L`. Backup flips the sign exactly once per complete board move.

### Make/unmake rather than cloning `Game`

`Game` owns a fixed 513-entry exact repetition history, so copying the complete object for every MCTS traversal would be disproportionately expensive. `GameUndo` stores only:

```text
previous Position
previous RuleCounters
previous ZobristHash
history length
reversible-window start
128-bit history fingerprint components
```

The stale array cells above restored history length remain physically present but are logically invisible. Thus every simulation mutates one `Game` in place and restores it exactly afterward.

### Optional repetition claim

Threefold repetition is claimable under the selected rules, not automatically terminal. MCTS therefore appends a virtual action represented internally by `Move::EMPTY` only when a claim is available. No legal board move can equal `Move::EMPTY`.

The claim action has exact value `0` and prior `0`. It becomes selectable under PUCT when searched continuations are worse than the guaranteed draw. At a claimable newly evaluated leaf, value is clamped to at least zero because the player to move owns that exact fallback action.

### Adjudication boundary

A `NeedsAdjudication` game state is never silently converted to draw/win. Search calls an `Adjudicator`. If no external adjudicator/tablebase resolves the state, search returns `AdjudicationRequired`.

### Policy arena

The evaluation hash bucket keeps its compact 16-byte W/D/L payload. Priors live in a caller-backed flat `f32[]` policy arena.

A `u32` policy handle packs:

```text
bits 0..23   start offset in f32 arena
bits 24..31  move_count - 1
```

This covers legal policy arrays of 1..256 moves and up to 16,777,215 stored float positions without increasing `EvaluationPayload` size.

Cache and policy arena are lifecycle-coupled. If the monotonic policy arena is exhausted, both are cleared together; already-expanded nodes retain their edge priors and remain valid.

### Search graph cycles

A TT makes MCTS a graph. Every simulation therefore carries fixed path arrays of `NodeId`, `EdgeId`, and `GameUndo`. Before following a TT child, its `NodeId` is checked against the current path. A repeated node on that same simulation path is backed up as draw and traversal stops. This is a search-safety rule; actual threefold claims are still decided by exact `GameHistory`.


## 13. What is frozen after v0.6.0 validation

After tests/perft/hash benchmark pass on the target Android device, the following are considered stable interfaces:

- `Position` bitboards;
- magic/table move generation;
- `Move(u64)` layout;
- `apply_move` semantics;
- exact `PositionKey`;
- incremental `ZobristHash`;
- `SearchKey` semantics;
- four-way caller-backed TT shape;
- caller-backed MCTS node/edge arenas;
- `GameUndo` make/unmake semantics;
- PUCT value-sign convention and full-move evaluator policy interface;
- fixed policy-arena handle format;
- virtual claim-draw action semantics;

Further work should move upward into neural inference, batching, root exploration noise and self-play/training instead of repeatedly reworking the move generator or base PUCT memory model.

## 14. Required validation before neural backend / self-play

Run:

```bash
cargo test --release
cargo run --release --example perft -- 10
cargo run --release --example benchmark -- 2000
cargo run --release --example hash_tt_benchmark -- 1000000
cargo run --release --example mcts_smoke -- 128
```

Required correctness conditions:

- all existing movegen/differential/game tests pass;
- incremental Zobrist always equals full recomputation;
- TT rejects same-hash/different-key probes;
- four-way replacement tests pass;
- evaluation cache round-trips exact payloads;
- MCTS arena fails explicitly rather than growing;
- make/unmake restores exact search key, Zobrist hash and history state;
- PUCT root visits and root-edge visit accounting are consistent;
- a one-hot evaluator prior is honored on the exact generated `Move[]`;
- backup flips value exactly once per complete board move (child loss becomes parent-edge win);
- a claimable threefold position receives the virtual draw action;
- search returns the caller's `Game` exactly to its root state after every simulation;
- canonical `perft(10)` remains exactly `22_449_922`.

Performance is recorded, not used to relax correctness.


## 15. Target-device baseline recorded before v0.6.0

The Android/Termux validation of v0.5.0 produced:

```text
canonical perft(10) : 22,449,922 nodes
perft throughput    : 16,023,481 nodes/s
generate-only       : 34,004,411 moves/s
cached metadata     : 5.1 ns/move
recomputed metadata : 9.1 ns/move
metadata ratio      : 1.776x
Zobrist incremental : 0.951 ns/op
Zobrist recompute   : 32.927 ns/op
TT hit              : 2.740 ns/op
```

The v0.5 hash benchmark emitted an `unused_assignments` warning around the incremental loop. v0.6.0 removes that assignment while retaining `black_box` around the actual computed child hash, so the cleaned benchmark must be rerun before comparing exact nanosecond values. The correctness results and canonical perft value are unaffected.


## 16. v0.6.1 regression decision

In v0.6.1 the optional threefold-claim action was exposed for `GameStatus::ClaimableDraw`. Automatic draw conditions are resolved first and are terminal. v0.6.2 supersedes this section by additionally implementing the pre-declared-move claim described in section 17.2.

The original MCTS repetition test used a two-king cycle. That fixture reaches the automatic unchanged-material endgame limit before the third occurrence, so an expanded node with a claim edge was the wrong expectation. The corrected test uses four kings, where the third occurrence happens before the applicable automatic limits. A separate regression test locks in the precedence rule: terminal automatic draw > optional repetition claim.

No move encoding, legal-move semantics, TT identity, PUCT equation, arena layout, or evaluator contract changed in v0.6.1.


## 17. v0.6.2 correctness review and hardening decisions

This section records the review decisions that are binding before a neural backend is connected.

### 17.1 Draw counters are not doubled

A review suggested converting the 5/15/25/30/60 rule limits to twice as many plies. That change is rejected. In the Russian sports rules a **move (`ход`) is the movement of one checker by one player**, and the partners make one move alternately. The engine counter names retain the conventional search term `*_plies`, but each increment already corresponds exactly to one such rules-defined move.

Therefore the comparisons remain: 5, 30, 60 for the applicable unchanged-material endings and 15/25 for the applicable king-only sequences. Regression tests lock the boundary immediately before and exactly on the limit. The side-specific 3-vs-1 and big-road counters continue to increment only when the designated chasing side moves.

### 17.2 Both threefold-claim forms are search actions

The rules permit a claim not only when the current position has already occurred three times, but also **before executing a declared legal move that would produce the third occurrence**.

`Game::move_creates_third_repetition(Move)` tests this against exact `PositionKey` history. MCTS represents the second form as `ClaimDrawByMove(Move)`: it carries the exact full packed move identity but points to the reserved `DRAW_CLAIM_NODE` and terminates with value zero without changing the board. The same board move remains separately available as a normal action.

If the current position itself is already claimable, pre-move draw aliases are omitted because `ClaimDraw` already guarantees the identical result and duplicate virtual actions would only increase branching.

### 17.3 Coupled cache/arena lifetime

Caller-owned storage may be reused for a new engine instance. Resetting only arena cursors is insufficient because old TT entries can contain stale `NodeId`s and old evaluation entries can contain stale policy handles.

`MctsEngine::new()` therefore performs a full coupled reset of:

```text
node/edge arena cursors
transposition table
evaluation cache
policy arena cursor
evaluator epoch
adjudicator epoch
```

Restoring an existing search in the future requires a different explicit constructor/API that restores **all** cursors and semantic epochs together; it must never be inferred from non-empty backing arrays.

### 17.4 Model and adjudicator semantic epochs

Expanded edge priors, node visit/value statistics, cached W/D/L, terminal adjudications and TT graph topology all depend on the evaluator/adjudicator semantics. Clearing only the NN cache after a weight update is incorrect.

Both interfaces expose `CacheEpoch { family, version }`. Before each search, the engine compares the active epochs. Any evaluator or adjudicator epoch change resets the complete coupled graph/cache state. A training worker must increment the evaluator version whenever model weights change.

### 17.5 Resource limits are budgets, not game outcomes

Fixed arrays remain non-negotiable, but capacity exhaustion must not convert into a false chess result or discard successful simulations.

- terminal nodes are checked before the depth budget;
- a depth/history boundary is evaluated as a leaf through the evaluator after exact terminal/adjudication checks;
- if node/edge capacity fills after successful simulations, `search()` returns accumulated statistics and `SearchStopReason`;
- if there is not enough capacity even to obtain one successful simulation, the capacity error remains a hard error.

`Game::play()` checks fixed history capacity before modifying position, counters or Zobrist state.

### 17.6 Numerically robust normalization

W/D/L and policy sums use `f64` intermediates. This prevents tiny positive `f32` sums from overflowing through a reciprocal in `f32`. Every normalized result is checked for finiteness before entering search statistics.

### 17.7 Confirmed hot-path optimizations

The following changes preserve semantics and reduce repeated hot-path work:

- PUCT scans `&edges[start..end]` contiguously;
- `cpuct * sqrt(N(parent)+1)` is computed once per node scan;
- evaluator priors are normalized exactly once on a cache miss;
- search expansion reserves edge slots without clearing entries that it immediately overwrites;
- exact repetition scans skip history cells with the wrong side to move;
- capture terminal deduplication scans only results emitted by the same source piece.

All move-generation changes remain subject to differential generation and canonical `perft(10) = 22_449_922`.

### 17.8 Encapsulation

`Game.position`, counters, history and incremental Zobrist state are private. Read-only getters are public. State mutation flows through `play`, `play_with_undo`, `undo` and construction methods so position/history/hash cannot be silently desynchronized by external code.

### 17.9 Judge-dependent five-move obvious-draw hook

`EndgameAdjudication::ObviousDrawFiveMoveRule` is intentionally an interface hook, not an automatically emitted `GameStatus` today. Detecting a rule phrased in terms of an objectively/obviously drawn position requires a tablebase or external adjudicator. The engine must not fabricate a mechanical classifier.

### 17.10 Move-buffer capacity is an explicit unresolved proof obligation

The current search scratch and packed policy-handle format support at most 256 generated legal full moves. Existing differential/random tests and practical positions fit this bound, but the repository does not yet contain a formal proof that 256 is the mathematical maximum for every legal 8x8 Russian-draughts position.

This is not to be hidden as an assumption. Before large-scale self-play, one of two things must be completed and tested:

1. prove and document a legal upper bound <= 256; or
2. replace the search-side bound/8-bit policy length with an explicit checked/configurable capacity without slowing the normal generator path.

Until then, large-scale training is intentionally not declared production-ready.

## 18. v0.6.2 validation gate

On the target Rust toolchain run:

```bash
cargo test --release
cargo run --release --example perft -- 10
cargo run --release --example benchmark -- 2000
cargo run --release --example hash_tt_benchmark -- 1000000
cargo run --release --example mcts_smoke -- 128
```

Required invariant: canonical `perft(10)` remains exactly `22_449_922`. New regression tests cover pre-move threefold claims, draw-counter boundaries, cache epoch invalidation, stale-array reuse, partial resource stops, depth cutoffs, history preflight and subnormal W/D/L normalization.

## 19. v0.7.0 — neural boundary and self-play contract

### 19.1 Accepted baseline

The target Android/Termux ARM64 run of v0.6.2 is the acceptance gate for the search core:

```text
56 / 56 Rust tests passed
perft(10)              = 22,449,922
movegen generate-only  ~= 34.24 million moves/s
MCTS UniformEvaluator  ~= 1.07 million simulations/s
```

Therefore v0.7.0 does not change canonical move semantics, magic tables or packed `Move(u64)`.

The ARM64 hash microbenchmark also reported:

```text
incremental Zobrist ~= 36.9 ns/op
full recomputation  ~= 32.6 ns/op
```

This is retained as a profiling fact, not converted into a premature global design rule. The relative cost depends on position material, capture length, compiler target and the surrounding search path. Both implementations remain available until real NN-MCTS profiling justifies a change.

### 19.2 Neural state is not board-only

A network value for Russian draughts can depend on repetition and rule counters even when the visible board is identical. The model-facing `EvaluationState` therefore contains:

- the current exact `PositionKey` plus the previous 7 exact positions;
- current repetition count;
- reversible-history length;
- material-unchanged counter;
- king-only counter;
- 3+ kings vs lone king side/count;
- big-road chase side/count.

The state uses fixed primitive fields. It does not expose Rust `Option` layout in the FFI/training representation.

The history depth of 8 is a model-input design choice, not a replacement for exact rule handling. `GameHistory` remains authoritative for legal repetition claims and search identity still includes the full reversible-history fingerprint.

### 19.3 Policy identity is the complete packed move

`from * 32 + to` is only a coarse key. Russian multi-captures can share source and destination while differing in captured set/route result. All training targets and NN-facing legal action lists therefore use the complete packed `Move(u64)`.

Self-play stores a sparse target:

```text
PolicyTarget {
    move:   Move(u64),
    visits: u32
}
```

Normalization/temperature transformation is deferred to the trainer so raw MCTS information is not lost in the game worker.

Virtual draw-claim actions are deterministic rules actions, not board moves emitted by the neural policy. Their visit count is stored separately as `claim_visits` in `TrainingSample`.

### 19.4 Root Dirichlet noise is ephemeral

AlphaZero-style root exploration is configured by:

```text
root_dirichlet_alpha
root_noise_fraction (epsilon)
```

Noise is sampled once per `search()` root and mixed only during root PUCT scoring:

```text
P_root = (1 - epsilon) * P_model + epsilon * Dirichlet(alpha)
```

The stored `MctsEdge.prior` is never modified. This is required because:

- nodes may be reached through transpositions;
- evaluation cache must remain model-pure;
- the same node can later become a non-root node;
- repeated self-play roots need fresh independent noise.

Virtual draw-claim edges receive no Dirichlet component.

A small deterministic xorshift64* RNG plus Marsaglia-Tsang gamma sampling is used only for exploration/self-play randomness. It is not cryptographic and is explicitly seedable per worker/game.

### 19.5 Batch neural contract

The model backend contract is fixed as flat caller-owned arrays:

```text
BatchEvaluationRequest[]
Move[]      (flat legal-move ranges)
f32[]       (flat prior output ranges)
Wdl[]       (one per request)
```

Each request stores `move_offset` and `move_count`; no request owns a `Vec` or heap allocation.

`BatchAsEvaluator` allows this backend to drive the existing synchronous tree search with a batch of one. This version intentionally separates **API stabilization** from the next performance step: a multi-leaf/multi-game scheduler will aggregate multiple requests before calling `BatchEvaluator::evaluate_batch` without changing the network-facing ABI again.

### 19.6 Self-play memory model

Self-play uses only caller-owned arrays:

```text
TrainingSample[]
PolicyTarget[]
MctsNode[]
MctsEdge[]
TT buckets[]
Eval buckets[]
Policy cache f32[]
```

No `Vec`, `HashMap`, linked list or per-sample heap allocation is introduced in core/self-play code.

For every played position:

1. clear node/edge arena + TT search graph;
2. preserve model evaluation cache and policy arena if evaluator epoch is unchanged;
3. run exactly `simulations_per_move` successful simulations;
4. reject a resource-shortened search instead of producing a lower-budget target;
5. store exact root visit counts;
6. select the played action using configured temperature;
7. apply the move and continue.

Fresh root statistics are preferred for training-target comparability. Expensive NN evaluations remain reusable across moves/games through the separate evaluation cache.

### 19.7 Temperature and result targets

For early plies, self-play samples action `a` with weight:

```text
N(a)^(1 / temperature)
```

After `temperature_plies`, temperature is set to zero and the most visited action is chosen.

When the game finishes, every sample receives the final value from the side-to-move perspective at that sample:

```text
+1 winner side
 0 draw
-1 loser side
```

A technical `max_plies`/history-budget stop is **not** a chess result. Samples remain `TRAINING_VALUE_UNSET = 2` and are not valid training examples until externally resolved/discarded.

### 19.8 Fixed 256-action obligation remains explicit

The generic generator accepts a caller buffer larger than 256, but MCTS scratch and packed policy-cache handles currently assume at most 256 legal full moves.

`move_count_stress` therefore uses a 4096-entry output array to sample arbitrary valid bitboard placements and report the largest observed legal move count and any positions exceeding 256. This is evidence, not a formal proof. Large-scale training is not declared production-ready until the bound is proved or the search-side policy-length encoding is widened.

### 19.9 v0.7.0 validation gate

Run on the target toolchain:

```bash
cargo test --release
cargo run --release --example perft -- 10
cargo run --release --example mcts_smoke -- 128
cargo run --release --example selfplay_smoke -- 64 12
cargo run --release --example move_count_stress -- 1000000
```

Required invariant remains:

```text
perft(10) = 22,449,922
```

The self-play smoke may end by `MaxPlies` with `outcome=None`; that is expected for the deliberately strengthless `UniformEvaluator` and demonstrates that a technical cutoff is not mislabeled as a draw.


## 20. v0.8.0 — true multi-leaf batching

### 20.1 Decision

The network boundary introduced in v0.7 is retained unchanged. v0.8 implements the missing scheduler inside MCTS instead of inventing a second neural API. `search_batched()` gathers several unevaluated leaves, calls `BatchEvaluator::evaluate_batch()` once, then expands and backs up all returned leaves.

The synchronous `search()` path remains available for debugging, CPU-only evaluators and A/B validation. No move-generation semantics, `Move(u64)` bits, magic tables, game rules, TT identity or node/edge record layout are changed.

### 20.2 Fixed-memory batch workspace

For batch capacity `B`, the caller provides:

```text
BatchEvaluationRequest[B]
Wdl[B]
PendingEvaluation[B]
Move[B * 256]
f32[B * 256]
NodeId[B * (MAX_SEARCH_DEPTH + 1)]
EdgeId[B * MAX_SEARCH_DEPTH]
```

`BatchSearchWorkspace` only borrows these slices. It allocates nothing. This keeps accelerator staging explicit and allows application code to place buffers on stack, static storage, a dedicated arena or externally managed pinned memory.

### 20.3 No GameHistory cloning

Collecting a batch does not clone `Game` or its 513-entry exact history. During traversal, the normal `play_with_undo()/undo()` path is used. Once a network leaf is found, only these items survive until inference returns:

- `EvaluationState` (last eight exact positions + rule counters);
- exact `SearchKey` and `search_hash`;
- the full generated `Move(u64)` array for that leaf;
- current/pre-move draw-claim bits;
- compact `NodeId` / `EdgeId` path used for backup.

The mutable `Game` is restored to the root immediately after leaf collection.

### 20.4 Virtual visits and duplicate suppression

Every deferred path receives one temporary visit on each node/edge in the path. Value sums are not changed. This is deliberately a **virtual visit**, not a fabricated game value. Its purpose is to reduce repeated selection of the same branch while a batch is being filled.

An unexpanded deferred node additionally carries `NODE_EVALUATING`. If a transposition reaches that same node before inference completes, the collector does not enqueue a duplicate request. It finishes the current partial batch instead.

Before real backup, all temporary visits are removed. Therefore stored root visits, policy targets and Q values contain only completed simulations.

### 20.5 Batch failure invariant

If the backend returns `EvaluationError`, or final expansion fails, every still-pending path has its virtual visits removed and every pending `NODE_EVALUATING` flag is cleared. A failed batch must not poison the next search using the same arenas. A regression test performs a failing batch and then successfully reuses the same engine with the same model epoch.

### 20.6 Cache interaction

Evaluation-cache hits are completed synchronously and are never sent to the backend. Only misses consume batch slots. New batch results are normalized once, inserted into the same evaluation cache/policy arena used by synchronous MCTS, and then expanded. Thus batching does not create a second cache or alternate policy representation.

### 20.7 Root noise and transpositions

Dirichlet noise remains root-local and ephemeral. The first simulation may require a batch of one to evaluate the unexpanded root. After root expansion, the noise vector is prepared exactly as in synchronous search and subsequent batched traversals use it during root PUCT selection. Stored priors remain model-pure.

### 20.8 Self-play

`run_self_play_batched()` is behaviorally equivalent to `run_self_play()` with respect to:

- exact `Move(u64)` policy targets;
- visit-count targets;
- draw-claim handling;
- temperature;
- final value assignment;
- rejection of resource-shortened searches;
- preservation of NN evaluation cache across played moves.

Only the leaf-evaluation transport changes.

### 20.9 Training-policy validity

Self-play requires `simulations_per_move >= 2`. One simulation only evaluates/expands an unvisited root and can leave every root edge at zero visits, which is not a normalizable AlphaZero policy target. The minimum is enforced in both synchronous and batched self-play.

`append_root()` still validates independently: total root visits across board and virtual draw-claim actions must be nonzero. `TrainingSample::policy_flags` explicitly tells the trainer whether the board-move policy has positive visit mass (`TRAINING_FLAG_BOARD_POLICY_VALID`). Draw-claim actions remain outside the board `Move(u64)` policy and are signaled separately (`TRAINING_FLAG_HAS_DRAW_CLAIM`, `claim_visits`). Therefore no trainer should ever normalize a zero board distribution implicitly.

### 20.10 Batch error cleanup regressions

The batch scheduler is regression-tested for failures beyond the first request: backend failure on batch two, one malformed WDL inside a returned multi-element batch, and edge-capacity exhaustion while pending results are being expanded. In every case all uncommitted virtual visits and `NODE_EVALUATING` flags are removed; already completed simulations remain valid.

### 20.11 Validation gate

Target-device validation for v0.8 must run:

```bash
cargo test --release
cargo run --release --example perft -- 10
cargo run --release --example mcts_smoke -- 128
cargo run --release --example batched_mcts_smoke -- 256
cargo run --release --example selfplay_smoke -- 64 12
cargo run --release --example batched_selfplay_smoke -- 64 12
```

Required invariant:

```text
perft(10) = 22,449,922
```

For `batched_mcts_smoke`, `NN evaluations / NN batches` must exceed 1 after root bootstrap when the tree has enough distinct leaves. Exact throughput with `UniformBatchEvaluator` is not a proxy for GPU speed; the purpose of this smoke test is to prove aggregation and search invariants.

## 0.11.1 replay publication portability

Android/Termux may reject hard-link creation with `EPERM`. The publication primitive is therefore `temp -> fsync -> existence re-check -> same-directory atomic rename -> best-effort directory fsync`. This preserves crash safety and atomic visibility under the replay contract that a `worker_id` has exactly one active writer. Concurrent self-play uses different worker IDs/directories. Published `.rdz` shards remain immutable and resume never reuses IDs already present in either the shard set or `games.tsv`.

## 21. v0.12.0 — performance pass without AlphaZero semantic changes

### 21.1 Optimization boundary

v0.12 deliberately changes execution strategy, not model/search semantics. The following contracts remain byte/behavior compatible with v0.11.1:

- `Move(u64)` layout;
- `PositionKey`, `SearchKey`, repetition and draw counters;
- legal move generation and canonical `perft`;
- MCTS/PUCT equations, virtual visits and root-noise semantics;
- `.rdnn` architecture/layout (`NN_ARCHITECTURE_ID = 1`, 103,108 f32 weights);
- `.rdz` dataset schema and training-target definition;
- full legal-move policy rather than lossy `from/to` actions.

This separation is mandatory: performance regressions may be reverted independently without invalidating old replay or trained models.

### 21.2 CPU backend dispatch

`CpuNetwork` has three runtime-selectable execution paths:

```text
Scalar  — portable numerical reference
NEON    — AArch64 / Android / Apple Silicon / ARM Linux
AVX2    — x86/x86-64 when runtime feature detection succeeds
```

`CpuNetwork::new()` chooses the best available backend. `CpuNetwork::new_with_backend()` is used by conformance tests and benchmarks.

The same model weights are consumed directly by every backend. No reordered or architecture-specific model file is persisted.

The crate remains `#![deny(unsafe_code)]`. Architecture intrinsics are the only exception: narrowly scoped SIMD wrapper functions carry local `#[allow(unsafe_code)]` annotations because `std::arch` loads/stores require `unsafe`. The wrappers operate only on fixed eight-f32 slices owned by `CpuNetwork`; runtime feature detection occurs before selecting AVX2, and AArch64 NEON is baseline. No search/rules/dataset code receives an unsafe exemption.

### 21.3 SIMD is across independent positions

The optimized trunk uses a fixed structure-of-arrays layout:

```text
feature[0] : lane0 lane1 ... lane7
feature[1] : lane0 lane1 ... lane7
...
```

`NN_CPU_BATCH = 8` was chosen because it maps to:

- one AVX2 vector of eight `f32` values;
- two NEON vectors of four `f32` values.

A convolution coefficient is broadcast once and applied to eight independent positions. Lanes never interact, so batching cannot leak information between games/states.

The scalar backend executes the same SoA algorithm without architecture intrinsics and is the reference for SIMD conformance.

### 21.4 True batched trunk

Before v0.12, `BatchEvaluator::evaluate_batch()` iterated requests and executed the complete CNN separately for every state. v0.12 encodes up to eight states into one SoA workspace and evaluates stem + four residual blocks + value head together.

Requests longer than eight are processed in deterministic chunks without changing flat `move_offset/move_count` semantics.

No heap allocation occurs inside `src::nn` inference.

### 21.5 Residual buffer alternation

The trunk owns three feature buffers A/B/C. Four residual blocks are evaluated as:

```text
block 0: A -> B -> C + A
block 1: C -> B -> A + C
block 2: A -> B -> C + A
block 3: C -> B -> A + C
```

This avoids `mem::swap`/copying large feature tensors after every block. Because architecture v1 fixes an even four-block trunk, final features always reside in A.

### 21.6 Sparse exact-move scorer

The policy input is still exactly 232 features:

```text
32 global
32 from-square trunk features
32 to-square trunk features
32 captured-square mean features
32 from one-hot
32 to one-hot
32 exact captured mask
 8 move metadata
```

The optimized scorer does not materialize/multiply all 232 dense values. One-hot and capture-mask terms are added directly from their corresponding weights; only dense 32-wide feature groups use dot products. This preserves the mathematical policy head while removing many known-zero multiplications.

### 21.7 Backend correctness gate

`tests/nn.rs` compares the auto-selected backend against explicit scalar execution over a multi-position batch containing both sides-to-move. Required tolerance is `5e-5` for priors and W/D/L.

`nn_backend_benchmark` first prints the maximum numerical difference and only then reports throughput. A backend that is fast but outside conformance tolerance is not acceptable.

### 21.8 CPU self-play parallelism

A single batched MCTS already fills the eight CPU SIMD lanes well. Therefore CPU scaling uses several independent self-play workers rather than serializing all games through one CPU inference server.

`python/run_selfplay_workers.py` starts N `nn_selfplay_series` processes with distinct `worker_id`s. Each process owns:

- its own `CpuNetwork` and NN workspace;
- its own MCTS node/edge/TT/evaluation arenas;
- a deterministic seed substream;
- an immutable `worker_NNNN` replay namespace.

This provides real multi-core scaling without locks inside an MCTS graph. The flat `BatchEvaluator` ABI remains suitable for a future GPU inference service where aggregating many games into batches of 64–256 is useful.

### 21.9 Trainer hot path

The previous policy loss iterated every ragged sample in Python. v0.12 uses a segmented tensor formulation:

1. `owners` maps each legal move to its parent sample;
2. visit totals are computed with `scatter_add_`;
3. per-sample maxima use `scatter_reduce_(amax)`;
4. segmented log-softmax and cross-entropy are computed without a Python loop.

`trainer_selftest.py` checks both loss value and gradient against the previous reference formula.

CUDA staging can use pinned/non-blocking copies. DataLoader worker count is configurable but defaults to zero for Termux portability.

### 21.10 Best-validation checkpoint contract

Two checkpoints now have different meanings:

```text
<checkpoint>.pt       — latest epoch, used for crash resume
<checkpoint>.best.pt  — lowest validation-loss epoch
```

The exported `.rdnn` is loaded from the best checkpoint, not blindly from the final epoch. If a model is promoted, generation N+1 should continue from the promoted `*.best.pt` so optimizer state and exported weights refer to the same epoch.

### 21.11 Arena uncertainty

The previous normal approximation could produce `[1.000, 1.000]` after a finite perfect run because empirical variance was zero. v0.12 replaces it with a Wilson-style finite-sample interval over complete paired-opening scores.

It is still an approximate diagnostic because paired scores may include fractional draw points; it is not an encoded promotion rule.

### 21.12 Explicitly deferred items

**Subtree reuse** was deferred at this stage. v0.18 later tested delta-visit statistical reuse; v0.19 replaced it with fresh N/W statistics plus retained neural evaluations.

`LoneKingOnBigRoadFiveMoveRule` also remains `AdjudicationRequired`. The rule is conditional on whether a winning position has been achieved, so an unconditional draw at counter five would be incorrect. A future exact endgame/table adjudicator must resolve it.

Network width/depth, PUCT constants, temperature, replay format and policy representation are intentionally unchanged during this performance experiment.

### 21.13 v0.12 target-device gate

Run:

```bash
cargo test --release
cargo run --release --example perft -- 10
cargo run --release --example nn_backend_benchmark -- models/best_v3.rdnn 30
cargo run --release --example nn_mcts_smoke -- models/best_v3.rdnn 64
cd python
python selftest.py --model ../models/bootstrap_v1.rdnn
python trainer_selftest.py
```

Required correctness invariant:

```text
perft(10) = 22,449,922
```

Only after numerical conformance is established should scalar/NEON/AVX2 speedups be interpreted.


## 23. v0.15 — network architecture v2 and 800-simulation regime

### 23.1 Current network

The production network changes from 32×4 to **64 channels × 6 residual blocks**.
Input encoding and exact full-`Move(u64)` policy semantics are unchanged.

```text
41x8x8 -> Conv3x3 64 -> 6 residual blocks -> 64x8x8
Value: 64 -> FC64 -> 3 W/D/L logits
Policy per legal move:
  global 64 + from 64 + to 64 + captured-mean 64
  + from one-hot 32 + to one-hot 32 + captured mask 32 + metadata 8
  = 360 features -> FC64 -> scalar logit
```

Exact parameter count: **494,340 f32**. `NN_ARCHITECTURE_ID` is 2.
`NN_CPU_BATCH` remains 8; 64 channels are divisible by both NEON-4 and AVX2-8
vector widths. The policy SIMD dot helper is channel-width aware rather than
hard-coded to 32.

### 23.2 Function-preserving 32×4 -> 64×6 migration

The old best network is not discarded. `python/expand_model.py` duplicates each
old trunk channel twice. For widened convolutions each duplicated input
connection receives half of the old coefficient, so duplicated activations
produce the old result. Value and policy outgoing channel coefficients are split
the same way. The fixed 104 exact-move policy features are copied unchanged.

Residual blocks 5 and 6 start as identities: conv1 keeps deterministic random
weights while conv2 weights/bias are zero. Therefore they initially contribute
zero to the residual branch but conv2 can receive a useful gradient immediately.
The expander numerically verifies legacy/new logits before exporting.

### 23.3 Model compatibility

The RDNN byte-container format stays version 1, but architecture ID is an exact
shape contract. The v0.15 Rust `CpuNetwork` accepts architecture ID 2 only. Old
architecture-1 models remain preserved and are converted explicitly; no loader
may guess or partially reuse mismatched shapes. Dataset schema stays unchanged,
so existing replay is still semantically valid training input.

### 23.4 Search budget

The production AlphaZero search budget becomes **800 successful MCTS simulations
per move**. Rules, PUCT equations, root noise and target construction do not
change. `SelfPlayConfig::default()` and production NN self-play/arena examples use
800 when the CLI does not specify a value. Tests/diagnostic examples may continue
to request smaller explicit budgets.

Existing caller-owned search arenas are large enough for 800 simulations per
root. Capacity handling remains correctness-preserving: exhaustion returns a
partial search rather than fabricating a result.

### 23.5 Performance implication

This is intentionally not a cheap change. Residual convolution work grows
approximately with `blocks * channels^2`; 64×6 is about six times the residual
MAC work of 32×4, while 800/32 is a 25x search-budget increase. A long self-play
run must therefore be preceded by target-hardware measurement of backend speed,
service topology, batch occupancy and thermal stability.
