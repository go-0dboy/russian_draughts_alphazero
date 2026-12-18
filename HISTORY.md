> Архив прежних версий. Актуальные команды приведены в [README](README.md).

## 0.35 — надёжность до оптимизации

План после ревью: [PLAN.md](PLAN.md). Исправляются дедлайны NN и подэтапов,
валидность RDZ/траектории, согласованность арены, состояние AdamW,
атомарность публикаций, идентификация кэша и исключительное владение run.
Новая серия auto35, v2/gen001 остаются исходной точкой. Архитектура
6×64 и параметры поиска без изменения; результаты GPU ещё нужно измерить.


# Russian Draughts AlphaZero v0.25.0 (experimental)

## v0.25 — контроль силы и автономный запуск

На homeneuron из корня ветки 0.25, после проверки v2 и пробного
запуска до v3 по инструкции ниже (используйте образ 0.25):

```bash
sudo docker build -f Dockerfile.selfplay -t draughts-selfplay:0.25 .
printf 'AZ_UID=%s\nAZ_GID=%s\n' "$(id -u)" "$(id -g)" | sudo tee /etc/az-training.env
sudo install -m 644 az-training.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now az-training.service
sudo journalctl -fu az-training.service
```

Остановка и отключение автозапуска: `sudo systemctl disable --now az-training.service`.
Шаблон рассчитан на /home/go_0dboy/az-training, локальный базовый образ
draughts-p100:0.20 и Docker с GPU. Завершает работу на v12. После перезагрузки
продолжает с сохранённого состояния. Для изменения цели отредактируйте
установленный unit, выполните daemon-reload и перезапустите службу.

Каждые 5 версий от v2 (v7, v12) latest играет с champion 100 пар по 800
симуляций на ход. --every 0 отключает новые матчи. Если турнир прерван,
он повторяется целиком перед следующей самоигрой. При ошибке арены цикл
останавливается до успешного повтора. Latest продолжает обучение независимо
от победы. Результат в auto/vNNNNNN/arena.json, журнал в arena.log.
Относительный Elo по доле очков завершённых пар, без абсолютной привязки.
При 0 или 100% оценка отсутствует. Интервал Хёффдинга 95% для среднего
счёта одного фиксированного матча при независимых дебютах, без поправки
на серию матчей. Неполные пары учитываются границами 0 и 1. Для замены
нужны минимум 95% полных пар и нижняя граница выше 50%.

Перед блоками, обучением и турниром проверяется свободное место (5 ГиБ).
Это порог остановки, не гарантия места до конца блока. Удаление по умолчанию
отключено. Только --prune удаляет завершённые блоки самоигры вне активного
окна перед следующим циклом, сохраняя два последних поколения, gen001,
веса, журналы поколений и checkpoint. Старые эксперименты после удаления
данных нельзя точно воспроизвести. Ниже приведены инструкции прошлых версий.
## v0.24 — парная арена с двумя сервисами Torch

nn_match без AZ_TORCH_DEVICE по-прежнему использует Rust CPU.
При AZ_TORCH_DEVICE=cuda или cpu каждая модель получает отдельный процесс
Torch с собственными весами и очередью. До 32 параллельных пар.
Параметр AZ_TORCH_BATCH задаёт предел пакета каждой модели (8–256).
Результат считается только по полным парам. Последняя строка успешного
запуска — JSON. При отсутствии полных пар процесс возвращает код 1.
Champion автоматически не меняется. Пример для homeneuron после получения v3:

```bash
sudo docker build -f Dockerfile.selfplay -t draughts-selfplay:0.24 .
sudo docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -e AZ_TORCH_DEVICE=cuda -e AZ_TORCH_BATCH=128 \
  -v "$HOME/az-training:/data:ro" draughts-selfplay:0.24 \
  nn_match /data/auto/v000003/model.rdnn /data/models/candidate_v2.rdnn \
  800 100 4 20261220 32
```

Образ 0.24 также содержит auto_train.py. Для обучения нужен доступ на запись.
Два процесса используют одну GPU. Сравните время с CPU на одинаковых
моделях и seed. Различия округления могут менять ход партии.
## v0.23 — автоматическая смена поколений на одной GPU

Для homeneuron нужны доверенные локальные models/candidate_v2.rdnn,
checkpoints/gen002.best.pt и replay/run_gen001 в ~/az-training.
Не загружайте чужие .pt. Перед первым запуском проверьте свободное место.
Из корня проекта при наличии локального draughts-p100:0.20:

```bash
sudo docker build -f Dockerfile.selfplay -t draughts-selfplay:0.23 .
sudo docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$HOME/az-training:/data" draughts-selfplay:0.23 \
  python -u python/auto_train.py /data --until 3
```

Повтор команды продолжает до указанной абсолютной версии. Для следующего
цикла увеличьте --until. После перезагрузки запустите команду снова.
В auto/state.json latest указывает на экспорт лучшей по validation эпохи
текущего поколения. Champion остаётся v2 до отдельного турнира.
В auto/v000003 лежат model.rdnn, train.best.pt, train.pt, cycle.log,
generation.json и блоки самоигры. Исходные данные не перезаписываются.
Блокировка Linux исключает второй одновременный запуск в этом каталоге.

По умолчанию 1000 попыток по 250, 32 потока, 800 симуляций, batch 256.
Если в блоке опубликовано меньше 90% партий или обнаружена ошибка,
цикл останавливается. Незавершённые .pending-* не используются.
После сбоя повторяется незавершённый блок или обучение текущего поколения
от родительского checkpoint. Сохранённые настройки должны совпадать.
Одна эпоха на окно до 10000 партий, 10% на валидацию. Это стартовые
экспериментальные настройки. Ограничение окна не удаляет старые файлы.
Контролируйте объём диска. --bootstrap запускает отдельный тест от v1
в auto-test, без импорта данных gen001. Не используйте его для продолжения v2.

## v0.22 — спорные окончания
Для точечного повтора остановленных игр первого запуска на homeneuron выполните `bash retry_gen001.sh`. Скрипт использует журналы gen001, исходную v1 и seed 20261219. Он собирает обновлённый образ поверх локального draughts-p100:0.20 и пишет только в ~/az-diagnostics. Список AZ_GAME_IDS должен содержать ровно запрошенное количество уникальных номеров через запятую. Для диагностики нужен новый run_id. Из-за пакетных вычислений траектории могут отличаться.

В nn_selfplay_shared и nn_match включён NeuralLeafCutoff. Для спорной позиции
по правилу большой дороги внутри расчётной ветви MCTS возвращает оценку WDL
нейросети без дальнейшего расширения узла. Это приближение, не точный арбитр.
В корне и при фактическом достижении позиции исход остаётся неопределённым.
Такие партии не публикуются для обучения. NoAdjudicator сохраняет строгий режим.

В отчёте самоигры leaf_cutoffs считает обращения к такой оценке (включая
повторные посещения и кэш), adjudication — остановленные попытки.
Для сравнения с v0.21 используйте отдельный каталог, прежнюю модель,
seed 20261219, 1000 игр, 800 симуляций, 32 потока, batch 256.
Сравнивайте число остановок, скорость и распределение исходов.
Форматы RDNN, RDZ и контрольных точек не менялись.


[GPU Self-play и результаты P100](archive/P100_SELFPLAY.md).

[Проверки, перенос данных и запуск на Tesla P100](archive/SERVER.md). Ниже сохранена история предыдущих версий.




## v0.19.2 — параллельная paired-arena

`examples/nn_match.rs` теперь умеет выполнять несколько независимых дебютных пар одновременно. Последний необязательный CLI-аргумент задаёт число `pair_workers`; значение по умолчанию `1`, поэтому старое последовательное поведение полностью сохраняется.

Каждый pair-worker владеет собственными `CpuNetwork A/B`, MCTS arenas, TT, `EvaluationCache`, `PolicyArena` и batch-workspace. Между потоками разделяются только неизменяемые веса моделей и атомарный счётчик следующей пары. Одна дебютная пара остаётся неделимой единицей работы: worker последовательно играет обе партии одного opening со сменой цветов, затем берёт следующую пару.

Opening seed по-прежнему зависит только от глобального `seed` и `pair_id`, поэтому расписание потоков не влияет на логическую постановку арены. В итоговый отчёт добавлена детерминированная `Checksum результатов`: при одинаковых моделях/seed/параметрах запуск с `pair_workers=1` и `pair_workers=N` должен дать одинаковую checksum и одинаковый W/D/L.

Пример четырёх параллельных пар:

```bash
cargo run --release --example nn_match -- \
  models/candidate.rdnn \
  models/best.rdnn \
  800 \
  25 \
  4 \
  2026092408 \
  4
```

Перед длинной ареной рекомендуется A/B-проверка на одном seed: сначала `pair_workers=1`, затем `pair_workers=4`; `Checksum результатов` должна совпасть.

## v0.19.1 — fresh MCTS graph + persistent neural evaluation cache

v0.19.1 closes the subtree-reuse experiment from v0.18/v0.19. Production self-play
again creates a **fresh MCTS graph for every real move** while preserving the exact
`EvaluationCache` and policy arena for the unchanged evaluator epoch. This is now the
only supported cross-root reuse mechanism.

Target-device A/B on 20 logical games with the same seed showed that structural
retained-subtree reuse was not semantics-preserving in practice: `reuse=off` produced
`game 00000010 = WhiteWin, 67 plies`, while `reuse=on` produced `Draw, 65 plies`;
three reuse fallbacks occurred. Structural reuse also failed to reduce NN work
(`476047` vs `476643` evaluations) and was slower in that run (`586.175 s` vs
`609.534 s`). The experiment is therefore rejected rather than hidden behind a
default flag. The code review also found two architectural hazards in the rejected
path: a capacity fallback restored the graph/RNG but not evaluation-cache/policy-arena
state, and retained child `NodeId`s could survive a TT-generation change while a new
path created another node for the same `SearchKey`.

Removed production code:

- `SelfPlayConfig::subtree_reuse`;
- `RootVisitBaseline` / delta-visit accounting;
- `root_hint` search APIs;
- `NODE_RETAINED_EVAL`, retained `network_value` and subtree preparation;
- fallback retry/RNG rollback specific to retained trees;
- retained-tree counters and the extra CLI argument in `nn_selfplay_shared`.

`MctsNode` returns to the compact 16-byte layout. `reset_search_graph()` clears only
node/edge search state and lazily invalidates the TT; the model evaluation cache stays
valid across played moves and avoids repeated NN inference for exact `SearchKey`
matches.

Self-play now exposes compact per-game search diagnostics (`SelfPlayStats`) for
completed calls: searches, simulations, TT hit/miss, evaluation-cache hit/miss and
root-edge visits. `nn_selfplay_shared` presents those metrics in Russian, separates
**completed games** from **published training shards**, reports the coverage of
search diagnostics, batch utilization and a short run conclusion. Machine-readable
`games.tsv`, `.rdz` and `.rdnn` formats are unchanged.

Current shared self-play command (there is no subtree-reuse argument):

```bash
cargo run --release --example nn_selfplay_shared -- \
  models/best_v3_a2.rdnn replay 20 800 256 2026092304 v0191 4 2 50
```

Required acceptance gate:

```bash
cargo test --release
cargo run --release --example perft -- 10
cargo run --release --example nn_backend_benchmark -- models/best_v3_a2.rdnn 20
```

Canonical perft remains `22_449_922` at depth 10.

### Historical experiment: v0.19.0 (rejected)

The section below documents the fresh-stat retained-subtree experiment for auditability.
It is **not** the current production architecture.


## v0.19.0 — fresh-stat subtree reuse with retained neural evaluations

v0.18 proved that carrying historical PUCT N/W statistics into the next root while
still demanding 800 new simulations makes search much deeper and substantially
slower. v0.19 changes the reuse contract: **tree/evaluation work may survive, search
statistics do not**.

Before every reused real root, all retained node/edge `visits` and `value_sum` fields
are reset to zero and the TT graph generation is invalidated. Previously expanded
non-terminal nodes keep their legal action ranges, pure NN priors, child links and a
new `network_value` field containing the raw `win-loss` output from the evaluation
that originally expanded the node. Such nodes become retained leaves. On the first
visit in the new root search they return this stored value and become expanded again
without move generation, evaluation-cache lookup or neural backend work.

This deliberately recreates fresh-search accounting:

```text
new root N/W       = 0
new root-edge N/W  = 0
policy target      = ordinary visits from this search only
PUCT               = sees no historical visits or Q values
Dirichlet noise    = regenerated for the current root
```

`RootVisitBaseline` remains in the search API, but self-play reuse prepares a zeroed
graph, so the baseline is zero. A deterministic two-ply test requires `reuse=on` and
`reuse=off` to produce byte-identical training samples/targets.

The retained graph still uses the stable fixed arena; unreachable allocations are not
yet compacted. If it fills, the current attempt is discarded and retried from a fresh
graph with the root-noise RNG restored.

`nn_selfplay_shared` now reports:

```text
reused roots
retained prepared: nodes / edges
retained eval hits
eval cache hit / miss
fresh edge visits
reuse fallback reset
```

The existing exact evaluation cache is intentionally left enabled. This lets A/B
measure whether structural retained leaves save work beyond the cross-move cache that
already existed with `reuse=off`.

Recommended A/B:

```bash
# fresh graph + persistent evaluation cache
cargo run --release --example nn_selfplay_shared -- \
  models/best_v3_a2.rdnn replay 4 800 256 2026092302 v019_off 4 2 50 0

# fresh N/W + retained evaluated subtree
cargo run --release --example nn_selfplay_shared -- \
  models/best_v3_a2.rdnn replay 4 800 256 2026092302 v019_on 4 2 50 1
```

With root noise and the same seed, the intended invariant is that retained evaluation
reuse does not inject historical search statistics. Any speedup must come from avoided
movegen/cache/backend work, not from silently changing the 800-simulation budget.

## v0.18.0 — historical statistical-reuse experiment (superseded by v0.19)

This release changes **search-state lifetime**, but not rules, network math, the
`.rdnn`/`.rdz` binary schemas, Move(u64), SearchKey, or the configured number of
**new** simulations per move. Production self-play still asks for 800 new MCTS
simulations at every root.

### Exact selected-child reuse

When `SelfPlayConfig::subtree_reuse` is enabled (default), the exact child node
selected on the previous real move is supplied directly as the next root. The
MCTS arena and current TT generation therefore survive across played moves.
Historical node/edge statistics remain available to PUCT as a warm start. A
fresh root Dirichlet vector is generated for every real move; noise is never
written back into model priors.

The child hint is safe across TT replacement because it is the stable arena
NodeId stored on the selected edge. If evaluator/adjudicator epochs invalidate
the graph, the normal epoch reset makes the hint invalid and search falls back
to a fresh root.

### Policy targets are **delta visits**, not historical totals

Before every root search, `RootVisitBaseline` snapshots the current root node and
all root-edge visit counters. Self-play then runs the full configured search
budget and records:

```text
target_visits(action) = visits_after(action) - visits_before(action)
```

Temperature sampling uses the same fresh visit deltas. Historical visits can
shape PUCT selection, but they are never written into the new `.rdz` policy
target. `TrainingSample::root_value` is likewise the mean value of the current
search delta rather than a historical all-time root mean.

This preserves an explicit training contract: every stored target describes the
work performed for the current real move, while the retained subtree only acts
as search context.

### Fixed-arena fallback

v0.18 deliberately does not compact the fixed MCTS arena. Unreachable branches
from older roots remain allocated until capacity pressure is encountered. If a
reuse search reaches node/edge capacity, that partial attempt is discarded, the
search graph is reset, the root-noise RNG state is restored, and the current move
is repeated from a fresh graph. No partial policy target is published.

`SelfPlayResult::reuse` reports:

```text
roots_reused
prior_node_visits
prior_edge_visits
fresh_edge_visits
fallback_resets
```

`nn_selfplay_shared` prints the aggregated counters and accepts one optional
final argument controlling reuse (`1/on/true`, default on; `0/off/false` to get
the old fresh-tree baseline).

Recommended A/B gate on the expanded v3 model:

```bash
# reuse off
cargo run --release --example nn_selfplay_shared -- \
  models/best_v3_a2.rdnn replay 4 800 256 2026092304 reuse_off 4 2 50 0

# reuse on — same logical games / seed
cargo run --release --example nn_selfplay_shared -- \
  models/best_v3_a2.rdnn replay 4 800 256 2026092304 reuse_on 4 2 50 1
```

Compare completed games, samples, NN evaluations, elapsed time, reused roots,
prior visits, fresh visits and fallback resets. The two modes are not expected
to choose identical moves: retained PUCT statistics intentionally change search
behavior. The correctness invariant is instead that each stored policy contains
only fresh visit deltas from the current budget.


## v0.17.0 — lazy TT reset, branch-hoisted convolution, expanded-model channel-pair compression

This release continues the performance-only line. Russian-draughts rules,
`Move(u64)`, PUCT equations, history-sensitive `SearchKey`, 64×6 model format,
800-simulation budget and training-target schema are unchanged.

### Lazy MCTS transposition-table invalidation

`reset_search_graph()` no longer writes `TtBucket::EMPTY` through the whole TT on
every played move. The TT generation is now a **validity epoch**: probes accept
only entries from the current graph generation, stale ways are immediately
reusable, and a graph reset increments the epoch in O(1). A physical clear is
performed only when the 16-bit epoch wraps, preventing ancient NodeIds from
becoming valid again. `MctsArena::clear()` still resets node/edge cursors, so a
stale TT entry can never refer to a reused NodeId. The NN evaluation cache is
unchanged and continues to survive played moves.

### Fixed-8×8 convolution border hoisting

The direct 3×3 kernel previously checked `0..8` bounds inside the innermost
cell loops. Because the board is permanently 8×8 and kernel offsets are only
0/1/2, v0.17 uses three fixed destination ranges (`1..8`, `0..8`, `0..7`).
Boundary handling is therefore performed once per kernel offset rather than for
every multiply-add. Valid cells and accumulation order are unchanged.

### Exact paired-output compression for freshly expanded models

`expand_model.py` duplicates every old trunk output channel into an exact pair.
Until training breaks that symmetry, computing both output channels is wasted
work. At model construction v0.17 verifies, weight-for-weight and bias-for-bias,
that every **active** convolution emits exact `(0,1), (2,3), ... (62,63)`
pairs. Identity residual blocks require no check because they preserve their
input exactly.

When the invariant holds, convolution computes only the even output channel and
copies its complete 8×8×batch feature map to its odd partner. Inputs, residual
addition, value head and full-Move policy head remain 64-channel and therefore
keep the existing model contract. The shortcut is enabled automatically only
after exact structural detection. A trained model that no longer has paired
weights automatically falls back to the normal 64-output-channel kernel.

`nn_backend_benchmark` now uses the full scalar 64-channel path as the numerical
reference and prints an explicit full-vs-compressed A/B measurement. For the
current `best_v3_a2.rdnn` the expected diagnostics are:

```text
identity residual blocks skipped: 2/6
paired-output compression: available=true enabled=true
```

Recommended target-phone gate:

```bash
cargo test --release
cargo run --release --example perft -- 10
cargo run --release --example nn_backend_benchmark -- models/best_v3_a2.rdnn 20
cargo run --release --example nn_selfplay_shared -- \
  models/best_v3_a2.rdnn replay 4 800 256 2026092302 a2_800_v017 4 2 50
```

The last command deliberately repeats the same four logical games used by
v0.15/v0.16, so results, 241 samples and 75,289 NN evaluations provide a direct
semantic/determinism check while elapsed time measures the new execution path.



## v0.16.0 — movegen prefilter, reusable perft buffers, identity-block inference skip

This release is performance-only. Russian-draughts rules, exact `Move(u64)` policy,
PUCT/search semantics, the 64×6 architecture, the 800-simulation production
budget, `.rdz` and `.rdnn` formats are unchanged.

### Root man-capture prefilter

`generate_moves()` no longer enters `capture_dfs()` for every ordinary man.
Four board-wide `u32` shift/mask tests identify men that have an enemy on the
adjacent diagonal square and an empty landing square two ranks away. Only those
men enter the existing DFS. The DFS itself is unchanged and remains responsible
for multiple captures, mid-sequence promotion to flying king and the rule that
already captured pieces remain blockers until the complete move ends. Kings use
the existing exact path.

The prefilter has no new lookup tables and no heap allocation. The existing
10,000-position geometric differential test plus canonical perft remain the
correctness gates.

### Perft scratch buffers are allocated once per depth

`perft()` now creates one fixed 256-move array for every recursion depth and
reuses those arrays throughout the traversal. Previously every recursive node
constructed and zeroed a fresh 2 KiB move array. This optimization is specific
to the benchmark/reference traversal; MCTS already owns reusable workspaces and
therefore does not receive this part of the speedup.

### Exact identity residual-block skip

At `CpuNetwork` construction, every residual block is inspected once. A block is
marked as an inference-time identity only when every weight and bias of its
second convolution is **exactly zero**. Because the stem and every residual
output are ReLU-nonnegative, such a block computes `ReLU(x + 0) = x` and may be
skipped without changing the network function.

`expand_model.py` deliberately creates the two additional 64×6 blocks this way,
so an untrained `best_v3_a2.rdnn` can skip both during self-play. The condition
is recomputed whenever a model is loaded. Once training makes those conv2
weights nonzero, the shortcut automatically disappears. PyTorch training never
skips the block and therefore gradients are unaffected.

`nn_backend_benchmark` reports the number of skipped identity blocks. The
expanded bootstrap has exactly `2/6`; a fully trained architecture-2 model is
normally expected to report `0/6`.

Recommended target-phone gate:

```bash
cargo test --release
cargo run --release --example benchmark -- 20000
cargo run --release --example perft -- 10
cargo run --release --example nn_backend_benchmark -- models/best_v3_a2.rdnn 20
```

For the current expanded v3 baseline, repeat the same deterministic 800-MCTS
smoke workload used by v0.15 so elapsed time can be compared directly:

```bash
cargo run --release --example nn_selfplay_shared -- \
  models/best_v3_a2.rdnn replay 4 800 256 2026092302 a2_800_v016 4 2 50
```


## v0.15.0 — 64×6 network (~0.5M params) and 800-simulation production search

This release intentionally changes the neural architecture while preserving the
Russian-draughts rules, exact `Move(u64)` policy semantics, PUCT equations and
`.rdz` training-record schema. The current network is:

```text
41x8x8
  -> Conv3x3 64 + ReLU
  -> 6 residual blocks (64 channels)
  -> trunk 64x8x8

Value: global playable-square mean 64 -> FC64 -> W/D/L
Policy: 4*64 dense trunk features + 104 exact-move features
        = 360 -> FC64 -> scalar legal-move logit
```

The model contains exactly **494,340 float32 parameters** (`NN_ARCHITECTURE_ID=2`).
The `.rdnn` container format remains version 1, but architecture-1 (32×4) files
are deliberately rejected by the architecture-2 Rust loader so shapes cannot be
confused silently. Existing models are preserved by the updater.

`python/expand_model.py` migrates an architecture-1 model into 64×6 without
starting from random play. It duplicates the old 32 trunk channels with split
outgoing weights, maps the exact policy head, and makes the two added residual
blocks initial identities (random conv1, zero conv2). The tool verifies value and
policy logits before writing the new file. Example:

```bash
cd python
python expand_model.py ../models/best_v3.rdnn ../models/best_v3_a2.rdnn
```

The production self-play/search default is now **800 MCTS simulations per move**.
This is a deliberate quality change, not a performance-only change. Search arena
capacities remain sufficient; the larger network and 25x search budget make each
move substantially more expensive, so topology must be re-benchmarked rather
than reusing the old 8-worker/2-service result blindly.

Required migration gate on the target phone:

```bash
cargo test --release
cargo run --release --example perft -- 10
cd python
python expand_model.py ../models/best_v3.rdnn ../models/best_v3_a2.rdnn
python selftest.py --model ../models/best_v3_a2.rdnn
cd ..
cargo run --release --example nn_backend_benchmark -- models/best_v3_a2.rdnn 20
```

Before a long 800-simulation run, measure a few games first. A typical explicit
smoke command is:

```bash
cargo run --release --example nn_selfplay_shared -- \
  models/best_v3_a2.rdnn replay 4 800 256 2026092302 a2_800_smoke 4 2 50
```



## v0.14.0 — training correctness, bounded replay and fair inference

This release fixes correctness/reliability defects discovered under longer
training/replay runs before scaling self-play further.  Rules, PUCT equations,
`Move(u64)`, `.rdnn`, `.rdz`, network architecture and training target meaning
remain unchanged.

### Checkpoint lineage is authoritative

`python/train.py` now assigns every training run a `run_id`.  The latest
checkpoint stores the best weights for that same run internally, so export can
never silently load an unrelated file that merely happens to exist at the
`*.best.pt` path.  External best checkpoints carry `run_id`, target model
version, best epoch and checkpoint kind and are verified before being trusted.
Checkpoint writes use temp-file + fsync + atomic replace.  Exact `--resume`
also verifies the replay/train/validation manifests from the checkpoint and
refuses to continue if the shard set changed.

### Stable validation split and correct loss aggregation

Shard assignment is now a stable hash of logical game identity + immutable
payload identity.  Appending replay does not move old games between training
and validation.  Validation value loss is weighted by positions and policy loss
by valid policy samples, so metrics no longer depend on the final partial batch
size.  `trainer_selftest.py` explicitly verifies batch-size invariance and
append-stable splitting.

### Bounded replay mmap cache

`MixedReplayDataset` no longer keeps every shard open.  Replay is fully
CRC/semantic-validated once during trainer preflight; training then uses a
bounded LRU mmap cache (`--max-open-shards`, default 32).  Evicted immutable
shards are reopened without rescanning the entire payload.  The Dataset object
is reused across epochs instead of reopening/revalidating every game each
epoch.

### Shared inference shutdown/fairness

A client now checks service shutdown before submit and during all waits and
returns `EvaluationError::Unavailable` rather than hanging.  Unexpected service
termination marks every pending client failed.  Coalescing waits until the
actual deadline or a full batch instead of ending on the first notification.
Requests are collected round-robin across client slots.

Shared inference statistics now include request wait time, backend compute time
and a batch-size histogram.  `nn_selfplay_shared` also reports samples/s and NN
evaluations/s.

### Reproducible topology benchmarks

Shared self-play uses a run-global logical `game_id`; the seed depends on
`base_seed + logical_game_id`, not `worker_id`.  Changing 4/6/8 worker topology
therefore schedules the same logical games instead of generating a different
benchmark workload.

### CPU backend follow-up

Convolution now dispatches the selected SIMD implementation once per complete
convolution instead of matching the backend in every convolution multiply-add.
On x86-64 a one-position AVX2 chunk falls back to scalar because measured AVX2
setup cost can exceed its benefit at batch=1.  NEON remains enabled at batch=1
because the measured Android ARM64 backend is faster there.  Scalar remains the
numerical reference; new tests exercise batch-size sequence `8 -> 1 -> 7 -> 2`.

Before long runs, execute:

```bash
cargo test --release
cargo run --release --example perft -- 10
cargo run --release --example nn_backend_benchmark -- models/best_v3.rdnn 30
cd python && python trainer_selftest.py
```



## v0.13.0 — multi-game shared inference and fused CPU post-ops

This release is another **performance-only** step. Rules, `Move(u64)`, PUCT,
network weights/schema, replay records and training targets are unchanged.

### Shared multi-game inference

`src/shared_inference.rs` adds a CPU inference service. Independent self-play
MCTS workers keep private node/edge arenas, TT, history and random streams, but
submit neural leaves to a shared service. Pending requests from different games
are remapped into one fixed `NN_CPU_BATCH=8` SoA call. The service uses a tiny
configurable coalescing window (default 50 microseconds), skips that wait when a
full batch is already pending, and returns priors/WDL to the originating game.

The service is deliberately configurable as **N NN services x M game workers**.
One serialized service can maximize SIMD occupancy, while two or more services
can use additional CPU cores. The best topology is hardware-dependent and must
be selected by `games/hour`, not guessed.

Quick queue benchmark:

```bash
cargo run --release --example shared_inference_benchmark -- models/best_v3.rdnn 4 200 50
```

Real self-play benchmark (example: four games sharing two NN services):

```bash
cargo run --release --example nn_selfplay_shared -- \
  models/best_v3.rdnn replay 20 32 256 2026092213 perf13 4 2 50
```

Arguments after `run_id` are `game_workers`, `nn_services`, and
`coalesce_micros`. Replay remains partitioned by `worker_id`, so the existing
`replay_stats.py` and `run_stats.py` continue to work unchanged.

### Fused residual post-op

The second convolution of each residual block now performs its final
`residual-add + ReLU` in the convolution's post-processing pass. v0.12 performed
that as a separate full tensor pass. Convolution accumulation order and model
weights are unchanged; the optimization only removes memory traffic.

The policy head now computes the move-independent `bias + global trunk` term
once per hidden unit and position, then reuses it for every legal move. This
removes 64×32 repeated multiply-adds per candidate while preserving the exact
full-move scorer.

### Correctness gates

- scalar/NEON/AVX2 conformance remains mandatory;
- a new integration test exercises two simultaneous shared-inference clients;
- `perft(10)` remains exactly `22_449_922`;
- the previous independent multi-process launcher is retained as a benchmark
  alternative. On some CPUs independent NN instances may beat one shared
  service; v0.13 intentionally supports measuring both.

Subtree reuse is still deferred because it changes visit accounting semantics.



## v0.12.2 — stable working directory, central version and safe updater

The project now uses a **single stable working directory**:

```text
~/projects/russian_draughts_engine
```

Do not create a new working directory for every release. `[package].version` in
`Cargo.toml` is the single source of truth. Rust code exposes it as
`ENGINE_VERSION = env!("CARGO_PKG_VERSION")`; examples print that value at
startup instead of hard-coding a release number. Python command-line tools read
the same `Cargo.toml` through `python/project_version.py`.

Check the installed build with:

```bash
cargo run --release --example version
./update.sh --status
```

### Safe in-place updates

`update.sh` replaces only release-managed source paths from `.release-manifest`.
The following state is never release-owned and survives an update:

```text
models/
replay/
target/
.git/
.updates/
unknown user files in the project root
```

Typical future update:

```bash
cd ~/projects/russian_draughts_engine
./update.sh ~/storage/downloads/russian_draughts_engine_v0.12.2.zip
cargo test --release
```

With no archive argument, `./update.sh` selects the newest matching release ZIP
in `~/storage/downloads`. `--dry-run` validates without changing files,
`--status` shows the installed version and backups, and `--rollback` restores
the most recent source backup. Runtime/training state is preserved during both
update and rollback.

Packaged baseline models are copied into `models/` only when the destination
file is missing; user-trained models are never overwritten by the updater.


## v0.12.0 — portable batched CPU inference and training throughput

This release changes **performance plumbing only**.  The `.rdnn` architecture,
41-plane input schema, full-`Move(u64)` policy definition, PUCT/MCTS equations,
self-play target semantics, `.rdz` format and canonical move generator remain
unchanged.

### CPU inference backends

`CpuNetwork` is now a true structure-of-arrays batch engine with eight position
lanes (`NN_CPU_BATCH = 8`).  Runtime dispatch chooses:

```text
AArch64 / Android / Apple Silicon / ARM Linux -> NEON
x86/x86-64 with AVX2                         -> AVX2
anything else                                -> scalar reference
```

The same `.rdnn` file is used on every backend.  SIMD is applied across
independent positions, so there is no architecture-specific model conversion.
The scalar path remains the numerical reference and can be selected explicitly
through `CpuNetwork::new_with_backend()` for conformance tests. The crate keeps
`#![deny(unsafe_code)]`; only the small `std::arch` SIMD wrappers have local
unsafe exemptions required by NEON/AVX2 intrinsics. Rules, MCTS, replay and model
parsing remain safe Rust.

The residual trunk now evaluates up to eight requests together instead of
calling a complete CNN once per request.  Residual feature buffers alternate
without copying/swapping the full feature tensor.  The exact-move policy scorer
also exploits its sparse feature structure: one-hot source/destination and the
captured-square mask are added directly rather than multiplying hundreds of
known zeroes.

Run on the target machine:

```bash
cargo run --release --example nn_backend_benchmark -- models/best_v3.rdnn 30
```

The benchmark reports scalar vs auto-selected backend for batch sizes 1, 4 and
8 and first checks maximum W/D/L and prior differences.  Correctness comes
before speed: optimized output must remain within the regression tolerance of
the scalar model.

### Multi-core self-play

One MCTS already fills an 8-position NN batch well, so CPU scaling uses
independent self-play workers rather than putting several games behind one
serialized CPU inference thread.  Build the worker once and launch, for example,
four workers:

```bash
cargo build --release --example nn_selfplay_series
cd python
python run_selfplay_workers.py \
  ../models/best_v3.rdnn ../replay 200 32 256 2026092206 stage3 \
  --workers 4
```

Each process receives its own `worker_id`, MCTS arenas, evaluator, deterministic
seed stream and immutable replay directory.  `run_stats.py`/`replay_stats.py`
already aggregate all worker directories recursively.  The existing flat
`BatchEvaluator` ABI remains suitable for a later GPU server where batches of
64–256 from many games are useful; adding such a queue is intentionally not put
in front of the CPU SIMD backend because it would serialize otherwise parallel
CPU workers.

### Trainer hot path

- ragged policy cross-entropy is now a tensorized segmented log-softmax using
  `owners` + scatter operations instead of a Python loop per sample;
- CUDA transfers use pinned/non-blocking copies when available;
- `--num-workers` exposes DataLoader preprocessing parallelism (default `0` is
  the safest setting on Termux);
- every epoch still writes the **last** checkpoint for crash-resume;
- a separate **best validation checkpoint** is written whenever validation loss
  improves, and the exported `.rdnn` is loaded from that best epoch;
- `python/trainer_selftest.py` proves the vectorized policy loss and gradient are
  numerically equivalent to the previous implementation.

For generation-to-generation optimizer continuity, use the promoted model's
`*.best.pt` checkpoint as `--continue-checkpoint`, so the optimizer moments and
exported weights correspond to the same epoch.

### Arena interval

The old normal approximation could print `[1.000, 1.000]` after finitely many
perfect pairs.  `nn_match` now reports a Wilson-style finite-sample interval over
complete paired-opening scores.  It remains a compact uncertainty diagnostic,
not an automatic promotion rule.

### Deliberately unchanged / deferred

- v0.18 later adds subtree reuse with an explicit per-root visit baseline; v0.12
  itself intentionally used fresh graphs.
- `LoneKingOnBigRoadFiveMoveRule` is still surfaced as
  `AdjudicationRequired`.  The official rule depends on whether a *winning
  position* was achieved, so replacing it with an unconditional draw would be a
  rules bug.  It needs a precise endgame/table adjudicator, not a heuristic;
- network size, policy head, PUCT constants, temperature and replay schemas are
  unchanged, keeping v0.12 performance results directly comparable with v0.11.

Target gate: **81 Rust integration tests** plus
`perft(10) = 22_449_922`, `python selftest.py`, and
`python trainer_selftest.py`.

## v0.11.1 — reliable replay and reproducible training generations

This release deliberately keeps move generation, game rules, MCTS, neural architecture and binary model contract unchanged.  It hardens the *training system* around the already working AlphaZero loop.

### Immutable crash-safe self-play runs

`nn_selfplay_series` now writes into a run/worker namespace:

```text
replay/
  run_<run_id>/
    worker_0000/
      worker.meta
      games.tsv
      game_00000000.rdz
      game_00000001.rdz
      ...
```

- identity is `(run_id, worker_id, game_id)`;
- `worker.meta` records model family/version, MCTS budget, max plies, base seed and self-play noise/temperature settings;
- per-game seeds are deterministic from `(base_seed, worker_id, game_id)`;
- resume scans existing shards/journal and continues at the next game id;
- final `.rdz` files are never opened with truncate semantics;
- a shard is written to a hidden temporary file, fully synced, then atomically published with a same-directory rename after an existence re-check (Android/Termux-compatible);
- one truncated/adjudication/error game is journaled and the series continues; unresolved games are never relabeled as draws and are not published as training shards;
- `games.tsv` makes the exclusion rate visible instead of silently biasing the replay corpus.

### Semantic dataset validation

CRC32 remains a byte-integrity check, but Rust now additionally validates the meaning of every sample before writing and after reading:

- value is exactly `-1`, `0`, `+1` or `TRAINING_VALUE_UNSET`;
- history length/range, side alternation, exact `PositionKey` canonical form and board invariants;
- known policy flags and finite bounded root value;
- contiguous policy ranges with no orphan records;
- board-policy flag agrees with positive MCTS visits;
- every packed `Move(u64)` in the policy is regenerated by the authoritative Rust move generator from the sample position and must match exactly;
- no duplicate policy moves;
- selected board move must belong to the legal policy set, or an empty selection must correspond to a draw-claim action.

The stdlib-only Python reader mirrors all non-rule semantic checks (including packed-move cached metadata).  Rule legality is intentionally *not* reimplemented in Python; Rust remains the single rules authority.

### Mixed replay and validation split

`python/train.py` now builds one global sample index across all selected game shards.  DataLoader shuffling therefore produces batches containing positions from different games instead of training one correlated game at a time.

- `--val-fraction` reserves whole immutable game shards for validation, avoiding train/validation leakage within one game;
- `--replay-window-shards N` limits training to the latest N shards;
- `--min-source-version N` can exclude old generations;
- dataset arguments may be files or replay directories recursively containing `.rdz` files;
- epoch output reports train loss plus validation value/policy loss, value accuracy and policy top-1 agreement with the MCTS target;
- checkpoints record exact train/validation shard paths + CRC32 values and source model versions.

Optimizer lifecycle is explicit:

- `--init-rdnn`: new optimizer from exported parent weights;
- `--resume`: resume an interrupted training run for the same target model version;
- `--continue-checkpoint`: start generation N+1 from generation N while preserving AdamW state.

### Arena reporting

`nn_match` remains paired and deterministic, but now prints the opening seed and an approximate 95% interval for A's score computed over *complete opening pairs*.  No automatic model-promotion threshold is encoded.

The target gate for this release is 79 Rust integration tests plus the unchanged canonical `perft(10) = 22_449_922`.


## v0.10.0 — iterative training lifecycle and arena

This release keeps the frozen move generator, game rules, MCTS, batching and v1 neural contract unchanged. It closes the *iteration* loop around them:

- pure-Python `.rdz` inspection no longer imports NumPy/PyTorch;
- `.rdnn` can be loaded back into the PyTorch reference model exactly;
- `train.py` continues from the current `.rdnn` (or resumes optimizer state from a checkpoint) instead of silently reinitializing from bootstrap;
- multiple immutable self-play shards are accepted as replay input;
- the trainer exports the next versioned `.rdnn` directly;
- `nn_selfplay_series` generates many independently seeded immutable `.rdz` game shards;
- `nn_match` plays paired deterministic arena games with the same opening sequence and swapped model colors.

No automatic promotion threshold is encoded: arena reports W/D/L and aborted games; model acceptance remains an explicit training policy decision.

Компактный генератор легальных ходов русских шашек на Rust, ориентированный на MCTS/AlphaZero и горячий поисковый цикл.



## v0.9.0 — first real neural loop

`v0.9.0` closes the first complete AlphaZero data/model loop without changing the frozen move generator:

- stable `.rdz` training-shard format with explicit little-endian field serialization, versioned move/input schemas and CRC32;
- dependency-free Rust CPU neural backend implementing the existing `BatchEvaluator` contract;
- 41-plane canonical input (last 8 exact positions + playable mask + draw/repetition scalars);
- 32-channel, 4-block residual CNN;
- W/D/L value head;
- exact legal-move policy scorer over full `Move(u64)`, including the complete captured-piece mask — no lossy fixed `from/to` action space;
- stable `.rdnn` model format with model family/version epoch and CRC32;
- deterministic `models/bootstrap_v1.rdnn` (103,108 f32 weights, about 403 KiB);
- PyTorch reference model/trainer/exporter under `python/`;
- cross-language bootstrap conformance test against PyTorch W/D/L and priors;
- `nn_smoke`, `nn_mcts_smoke`, and `nn_selfplay_export` examples.

The Rust CPU backend is a correctness/reference backend, not the final accelerator. It performs the same model contract without heap allocation in `src`; later SIMD/Metal/CUDA/ONNX backends may replace it without changing MCTS or the dataset.

First commands after `cargo test --release`:

```bash
cargo run --release --example nn_smoke
cargo run --release --example nn_mcts_smoke -- models/bootstrap_v1.rdnn 64
cargo run --release --example nn_selfplay_export -- models/bootstrap_v1.rdnn selfplay.rdz 32 256
```

On a machine with Python/PyTorch:

```bash
cd python
pip install -r requirements.txt
python train.py ../selfplay.rdz --init-rdnn ../models/bootstrap_v1.rdnn --model-version 2 \
  --epochs 3 --checkpoint ../models/model_v2.pt --export-rdnn ../models/model_v2.rdnn
```

See `TRAINING_FORMAT.md` for the binary contracts.


## v0.8.2 — cache/input identity and self-play policy hardening

This corrective release addresses the last two reproducible pre-neural-network correctness defects found in review, without changing move generation or the packed `Move(u64)` format.

- `SearchKey` now includes a second 128-bit, **order-sensitive neural-context fingerprint**. Together with the existing repetition/rule fields, it makes the full `SearchKey` cover the ordered last eight exact positions and every scalar exported through `EvaluationState`. TT and evaluation-cache hits therefore require the same model input, not merely the same current board / draw-rule context.
- `search_hash` mixes this neural context as well, while the full 56-byte `SearchKey` is still verified after bucket selection.
- Hot MCTS code uses `Game::search_identity()` to compute the enlarged key and address hash together, avoiding a duplicate eight-position history scan.
- Regression tests reproduce the commuting opening sequences `a3-b4, h6-g5, c3-d4` and `c3-d4, h6-g5, a3-b4`. The final board is equal but the previous-position plane differs; both synchronous and batched evaluators must be called again and return the history-dependent value.
- self-play now requires `simulations_per_move >= 2`; one simulation can only expand an unvisited root and yields no normalizable edge-visit target.
- `SelfPlayBuffer::append_root()` independently rejects a root with zero total visits.
- `TrainingSample::policy_flags` exposes `TRAINING_FLAG_BOARD_POLICY_VALID` and `TRAINING_FLAG_HAS_DRAW_CLAIM`, so trainers never normalize an all-zero board policy and can keep virtual draw actions outside the ordinary move head.
- batch error regression coverage now includes failure on the second batch, one malformed returned element, and edge-arena exhaustion while a batch is being finalized; pending virtual visits and `NODE_EVALUATING` flags must always be cleaned up.

Expected target-device gate is now 72 tests plus the unchanged canonical `perft(10) = 22_449_922`.

## v0.8.1 — compile fix for multi-leaf batching

`v0.8.1` is a source-compatible compile-fix over `v0.8.0`. Rust parses a cast immediately followed by `<` ambiguously in the batched-search loop, so `pending_count as u32 < simulations` is now explicitly parenthesized as `(pending_count as u32) < simulations`. No search, move-generation, batching, policy, game-rule, or memory-layout semantics changed.

## v0.8.0 — true multi-leaf neural batching

`v0.7.0` passed the target Android/Termux gate: 60/60 tests, canonical `perft(10) = 22_449_922`, about 1.15M uniform-evaluator MCTS simulations/s, working self-play, and a 1,000,000-position move-count stress run with maximum observed legal move count 40 (`>256 = 0`).

`v0.8.0` keeps the move generator, packed `Move(u64)`, magic tables, game rules and synchronous MCTS semantics intact and adds the accelerator-facing search path:

- `MctsEngine::search_batched()` performs **true multi-leaf batching** rather than invoking a batch backend one request at a time;
- `BatchSearchWorkspace` is entirely caller-backed: requests, WDL outputs, legal moves, priors and pending search paths are ordinary fixed arrays/slices;
- no `GameHistory` clone is made for a pending leaf; the NN request stores `EvaluationState`, while the exact search path is retained as compact `NodeId`/`EdgeId` arrays;
- pending leaves receive temporary **virtual visits** so further PUCT traversals in the same batch are steered toward other leaves; virtual visits are removed before real backup and never become training statistics;
- an unexpanded node awaiting inference is marked `NODE_EVALUATING`, preventing duplicate NN requests through transpositions;
- one backend failure cancels all pending virtual visits/flags, leaving the engine reusable;
- `SearchStats` now reports `nn_batches`, `nn_evaluations` and `batch_stalls`;
- `UniformBatchEvaluator` provides a deterministic transport/search test backend;
- `run_self_play_batched()` uses the same training target format and game semantics as synchronous self-play, but routes every move search through true multi-leaf batching.

The batch capacity is a property of caller-provided workspace, not a compile-time property of the engine. Batch size 1 remains valid; CPU/GPU workers can choose a larger batch without changing the model ABI or MCTS node/edge layout.

New smoke commands:

```bash
cargo run --release --example batched_mcts_smoke -- 256
cargo run --release --example batched_selfplay_smoke -- 64 12
```

The `BatchEvaluator` boundary remains the model backend contract. A future PyTorch/ONNX/CUDA/NNAPI bridge only needs to implement `evaluate_batch`; no search-core rewrite is required.


## v0.7.0 — AlphaZero self-play boundary

`v0.6.2` is the accepted correctness/search baseline on the target Android/Termux ARM64 device: 56/56 tests passed, canonical `perft(10) = 22_449_922`, move generation measured about 34.2M moves/s, and the uniform-evaluator MCTS smoke test measured about 1.07M simulations/s.

`v0.7.0` deliberately does **not** rewrite the move generator. It adds the training-facing layer above the frozen core:

- ephemeral root Dirichlet noise (`alpha`, `epsilon`) applied only inside root PUCT selection; stored model priors are never modified;
- deterministic per-worker noise seeding;
- `EvaluationState`: last 8 exact `PositionKey`s plus exact draw-rule counters/repetition metadata, encoded only with primitive fixed-layout fields;
- `BatchEvaluator` + `BatchEvaluationRequest`: stable flat batched NN contract over exact full `Move(u64)` actions;
- `BatchAsEvaluator`: zero-allocation batch-of-one adapter so a batch-capable NN backend can already drive current MCTS;
- fixed `SelfPlayBuffer` over caller-owned arrays;
- sparse training policy targets store exact `Move(u64)` + MCTS visit count, never a lossy `from/to` index;
- virtual draw-claim visits are recorded separately from NN board-move policy targets;
- early-game temperature sampling from root visits and deterministic argmax after the configured ply;
- self-play clears node/edge/TT search graph between played moves but preserves NN evaluation cache/policy arena, giving each training target a fresh simulation budget without throwing away expensive model evaluations;
- a technical `max_plies` stop does **not** fabricate a draw. Such samples retain `TRAINING_VALUE_UNSET` and must be discarded or resolved externally;
- resource-shortened MCTS searches are rejected by self-play instead of silently producing lower-budget training targets.

The batched network **contract** is now fixed. Actual multi-leaf/multi-game scheduling that combines several requests into one GPU/accelerator call is the next performance layer; `BatchAsEvaluator` currently exercises the same backend with a batch of one.

The ARM64 benchmark in `v0.6.2` showed `ZobristHash::after_move` at ~36.9 ns and full recomputation at ~32.6 ns for the measured quiet starting move. Both paths remain available; no architecture is being distorted around one microbenchmark before profiling real neural MCTS/self-play.

## v0.6.2 — correctness hardening before neural self-play

This release incorporates the confirmed findings of the post-v0.6.1 review without changing the packed `Move(u64)` format or the canonical move semantics.

Correctness fixes and lifecycle rules:

- draw counters remain **per individual player move**. They are intentionally **not doubled**: the Russian rules define a move as one checker movement by one player;
- threefold repetition now supports both legal claim forms: claim on an already-third occurrence and claim **before a declared legal move** that would create the third occurrence (`ClaimDrawByMove(Move)`);
- a current-position claim suppresses redundant pre-move draw aliases, keeping PUCT fanout smaller without changing the available result;
- `MctsEngine::new()` clears TT, evaluation cache, policy arena and arena cursors as one coupled lifecycle, preventing stale `NodeId`/policy handles when caller-owned arrays are reused;
- `Evaluator::cache_epoch()` and `Adjudicator::cache_epoch()` identify model/adjudication semantics. Any epoch change resets the complete search graph, not only the evaluation cache;
- fixed node/edge capacity exhaustion after at least one successful simulation returns a partial `SearchResult` with `stop_reason` instead of discarding accumulated work;
- configured depth and history-capacity boundaries evaluate the current leaf; they are not silently scored as draws;
- W/D/L and policy normalization use `f64` intermediate sums and validate finite results, including subnormal `f32` inputs;
- `Game` internals are private and can only be changed through state-consistent methods; history-capacity preflight happens before mutation;
- PUCT scans one contiguous edge slice and hoists the parent exploration factor outside the action loop;
- capture-result deduplication compares only moves emitted by the same source piece, because `from` is part of the packed move identity;
- evaluation priors are normalized once on a cache miss rather than twice; search expansion reserves edges without first clearing entries it immediately overwrites.

Benchmark examples were also strengthened: the TT benchmark now reports one-hot-cache hits, distributed hits and exact-key misses; `mcts_smoke` reports simulations/s and expansions/s.

The five-move "obvious draw" adjudication enum remains an explicit external-adjudication hook; `Game` does not pretend to mechanically detect a judge-dependent obvious-draw condition.

One remaining pre-training contract is explicit: `DEFAULT_MOVE_BUFFER_CAPACITY = 256` is an engineering bound, not yet a formally proven mathematical maximum over all legal Russian-draughts positions. It must be proved or replaced by a checked/configurable search capacity before large-scale self-play.


## Основные свойства

- 32 игровые клетки представлены `u32` bitboard;
- `white`, `black`, `kings` — три `u32`;
- **один полный ход = один `u64` (ровно 8 байт)**;
- **все 64 бита используются**: идентичность хода + кэшированные метаданные горячего пути;
- никаких `Vec`, `HashMap`, `BTreeMap`, linked list и heap allocation в генераторе;
- выход ходов — обычный заранее выделенный массив;
- ходы простых — предвычисленные таблицы;
- ходы/лучи дамок — multiplication magic bitboards;
- обязательное взятие;
- простая бьёт вперёд и назад;
- дамка летающая;
- все завершённые варианты боя;
- превращение простой в дамку во время серии взятий;
- уже взятые шашки остаются блокерами до завершения полного хода;
- повторное взятие одной и той же шашки запрещено.

## Упаковка `Move` в 64 бита

```text
63          54 53    50 49    46 45 44 43 42 41      37 36      32 31                 0
+-------------+--------+--------+--+--+--+--+--+----------+----------+--------------------+
| order_key10 | capK 4 | capN 4 | C| E| K| P|  from 5    |   to 5   | captured bitboard  |
+-------------+--------+--------+--+--+--+--+--+----------+----------+--------------------+
```

Где:

- `captured bitboard` — `u32`-маска **всех** побитых за полный ход шашек;
- `to` — конечная клетка;
- `from` — начальная клетка;
- `P` — простая превратилась в дамку в течение хода;
- `K` — двигавшаяся фигура уже была дамкой в родительской позиции;
- `E` — фигура является дамкой после применения хода (`K || P`);
- `C` — ход является взятием;
- `capN` — заранее сохранённое число взятых фигур (`0..12`);
- `capK` — заранее сохранённое число взятых дамок (`0..12`);
- `order_key10` — готовый 10-битный статический ключ порядка ходов.

Свободных битов в `Move` версии 0.3.1 нет.

### Зачем дублировать вычисляемые данные

Это сознательная денормализация без увеличения размера `Move`.

Например, поиску больше не требуется делать:

```rust
mv.captures().count_ones()
```

для каждого повторного обращения к числу взятий. Теперь используется:

```rust
mv.capture_count()
```

что является только `shift + mask`.

То же относится к:

```rust
mv.is_capture()
mv.captured_kings_count()
mv.moving_is_king()
mv.ends_as_king()
mv.order_key()
```

`apply_move()` использует `ends_as_king` и больше не проверяет родительский `kings` bitboard для определения типа движущейся фигуры.

## Быстрый `from/to` key

Биты `32..41` специально расположены так, чтобы непосредственно представлять:

```text
from * 32 + to
```

Поэтому:

```rust
mv.from_to_key()
```

извлекается одной операцией `shift + mask`.

Это 10-битный coarse policy key (`0..1023`). Он **не является полной идентичностью сложного взятия**: два разных полного боя могут иметь одинаковые `from/to`, но отличаться `captured bitboard`.

## `order_key10`

Ключ рассчитан один раз при создании хода:

```text
bit 9      : is_capture
bits 5..8  : capture_count
bits 1..4  : captured_kings_count
bit 0      : promotes
```

То есть при сортировке по убыванию сначала идут взятия, затем более длинные взятия, затем варианты со взятием большего количества дамок, затем превращение.

Это **только поисковая эвристика** и никак не ограничивает правила русских шашек: генератор по-прежнему возвращает все допустимые завершённые варианты боя, а не только максимальные.

## Полная траектория взятия

Промежуточные посадки намеренно не сохраняются. При максимуме 12 взятий только 12 посадок требуют 60 бит, а вместе с исходной клеткой уже получается минимум 65 бит.

Для поискового движка дочерняя позиция полностью определяется:

```text
from + to + captured bitboard + promotion/type metadata
```

Если две геометрически разные допустимые траектории приводят к одной и той же дочерней позиции, они канонизируются в один поисковый ход.

## Использование без heap allocation

```rust
use russian_draughts_engine::{generate_moves, Move, Position, DEFAULT_MOVE_BUFFER_CAPACITY};

let pos = Position::initial();
let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
let count = generate_moves(pos, &mut moves);

for mv in &moves[..count] {
    println!(
        "raw={:#018x} captures={} captured_kings={} order={}",
        mv.raw(),
        mv.capture_count(),
        mv.captured_kings_count(),
        mv.order_key(),
    );
}
```

## Проверка

В `v0.6.2` подготовлено 56 regression/integration tests.

```bash
cargo test --release
```

Тесты включают:

- правила движения и взятия;
- обязательность боя;
- серии взятий;
- бой простой назад;
- немедленное превращение в дамку во время боя;
- летающую дамку;
- правило блокирования уже взятыми шашками до конца хода;
- magic lookup против независимого геометрического ray tracer;
- differential test быстрого генератора против отдельного медленного генератора на 10 000 псевдослучайных позициях;
- на каждой дифференциальной позиции проверяются кэшированные metadata: capture flag/count, captured kings, moving/ending king, order key и from/to key;
- `size_of::<Move>() == 8`;
- canonical perft стартовой позиции до depth 10.

## PERFT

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

Запуск:

```bash
cargo run --release --example perft -- 10
```

Значения называются `canonical perft`, потому что геометрически разные маршруты боя, приводящие к полностью одинаковой дочерней позиции, считаются одним поисковым ходом.


## v0.4.0 final hot-path check

This revision keeps the 64-bit move layout unchanged. It replaces the generic
move packer with specialized capture, quiet-man and quiet-king packers so known
flags do not need to be recomputed through a generic path. Capture counts are
already accumulated incrementally by capture DFS; no terminal popcount is used.

Run the one-shot benchmark before freezing the representation:

```bash
cargo run --release --example benchmark -- 2000
```

It reports: generation-only throughput, cached-vs-recomputed metadata cost, and
a generate + cached metadata + apply workload. After this measurement the move
format should be frozen and development should move on to search/MCTS.


## v0.4.0 game-state layer

The move generator is frozen at the v0.3.1 packed-u64 format. v0.4.0 adds a fixed-capacity game-state layer with no dynamic containers in `src`:

- exact 97-bit position identity packed into `u128` (`PositionKey`), so repetition detection has no hash-collision risk;
- fixed `[PositionKey; 513]` history;
- reversible-window optimisation for repetition scanning;
- win detection when the side to move has no pieces or no legal moves;
- threefold repetition exposed as a **claimable draw**, not silently converted to an automatic terminal result;
- counters for Russian-sport draw rules (material unchanged, king-only sequences, 3+ kings vs lone king);
- the five-move lone-king-on-big-road case is exposed as `NeedsAdjudication` because the official rule contains a winning-position exception;
- judge-dependent "obvious draw" adjudication is represented explicitly by `EndgameAdjudication` rather than guessed by the engine.

This layer is intended to be the state API consumed by MCTS/self-play.


## v0.5.0 — hashing / transpositions / fixed MCTS memory

The move generator and packed `Move(u64)` remain frozen. This release adds the search-memory foundation without `HashMap` or per-node heap allocation:

- incremental deterministic `ZobristHash(u64)`;
- exact `PositionKey(u128)` retained for board equality/repetition;
- compact 40-byte `SearchKey` containing exact position, rule state and a 128-bit reversible-history fingerprint;
- caller-backed four-way set-associative `TranspositionTable`;
- caller-backed four-way neural `EvaluationCache` with W/D/L + fixed policy-arena handle;
- fixed `MctsNode[]` / `MctsEdge[]` arenas addressed by `u32` IDs;
- tests for incremental-vs-recomputed hashes, full-key collision rejection, TT replacement, eval cache and arena capacity;
- `hash_tt_benchmark` for target-device measurement.

All architecture decisions, invariants, collision policy, draw-history handling and the planned TT/MCTS interaction are fixed in [`ARCHITECTURE.md`](ARCHITECTURE.md).

Validation:

```bash
cargo test --release
cargo run --release --example perft -- 10
cargo run --release --example benchmark -- 2000
cargo run --release --example hash_tt_benchmark -- 1000000
```


## v0.6.1 — threefold/MCTS regression fix

- Corrects the threefold-claim MCTS fixture: the former 1-vs-1 king cycle had already reached an automatic unchanged-material draw before the third occurrence.
- The claim-action test now uses a four-king reversible cycle, so the optional repetition claim is exercised before an automatic endgame limit.
- Adds a regression test that terminal automatic draw takes precedence over an optional repetition claim.
- Removes a duplicated source-level magic-key calculation in `king_attacks_from`; move semantics and magic tables are unchanged.
- `Move(u64)`, legal move generation, TT identity, PUCT layout and evaluator contract are unchanged.

## v0.6.0 — PUCT/MCTS search core

`v0.6.0` implements the first complete search loop on top of the frozen move generator and v0.5 hashing/TT foundation.

Key decisions:

- no `Game` clone per simulation: `Game::play_with_undo()` + `Game::undo()` restore the exact state while leaving the fixed history backing array in place;
- PUCT scans each node's contiguous `MctsEdge[]` range;
- edge Q is stored from the **parent player's** perspective; value sign flips once per complete board move during backup;
- nodes are shared through the four-way TT, making MCTS a graph rather than a pure tree;
- a path-local fixed node stack detects a transposition cycle and backs it up as a draw rather than following it forever;
- `ClaimableDraw(ThreefoldRepetition)` is an explicit virtual MCTS action with exact value `0`, not an automatic terminal result;
- judge/tablebase-dependent endings go through the `Adjudicator` trait; the core returns `AdjudicationRequired` instead of guessing;
- evaluator policy is defined over the **generated legal full `Move(u64)` array**, not a 1024-way `from/to` identity, because Russian multi-captures can share `from/to` while differing in captured masks;
- `EvaluationCache` is now backed by a fixed `PolicyArena`. Its 32-bit handle packs a 24-bit float offset and 8-bit `(move_count - 1)`, supporting all 1..256 legal-move arrays without enlarging the 16-byte evaluation payload;
- when the policy arena fills, the evaluation cache and policy arena are cleared together. Expanded MCTS nodes are unaffected because priors have already been copied to edges;
- `MctsEngine::reset()` clears node/edge arenas, TT, evaluation cache and policy arena as one coupled operation so stored indices/handles cannot outlive their backing storage.

No dynamic container is introduced in `src`.

MCTS smoke test with a deterministic uniform evaluator:

```bash
cargo run --release --example mcts_smoke -- 128
```

The uniform evaluator exists only to validate PUCT/TT/make-unmake before a neural backend is connected. It is not a playing-strength evaluator.

The test suite also pins two PUCT invariants explicitly: evaluator priors are attached to the exact generated full moves, and value backup changes sign exactly once for every completed board move.

## v0.11.1 Android/Termux publication fix

Shard publication no longer uses hard links. Some Android/Termux filesystems reject `link(2)`/`hard_link` with `EPERM` even inside the app home directory. A completed shard is now written to a hidden temporary file in the worker directory, fully flushed with `sync_all()`, checked again for an existing immutable destination, and atomically published with a same-directory `rename()`.

The replay namespace contract is one active writer per `worker_id`; parallel generators must use distinct worker IDs and therefore distinct worker directories. Resume scans both published shards and `games.tsv`, so failed game IDs are never silently reused.
