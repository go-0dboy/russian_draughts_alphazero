# Ревью кода Russian Draughts Engine v0.19.2

## Дополнение v0.19.2: параллельная арена

Изменён только инструмент `examples/nn_match.rs`; правила, MCTS/PUCT semantics, модель, `.rdnn`, `.rdz`, self-play и training pipeline не менялись. Арена теперь принимает необязательный `pair_workers` и динамически раздаёт целые дебютные пары worker-потокам через `AtomicU32`.

Инварианты оптимизации:

- одна пара остаётся двумя последовательными играми одного opening со сменой цветов;
- seed opening определяется только `seed` и `pair_id`;
- у каждого worker отдельные `CpuNetwork A/B`, MCTS arenas, TT, evaluation cache, policy arena и batch workspace;
- веса моделей разделяются только как immutable slices;
- `pair_workers=1` сохраняет последовательную семантику;
- итоговые результаты сортируются по `pair_id`;
- итог содержит FNV-1a checksum парных результатов для проверки воспроизводимости `1 worker` против `N workers`;
- стек arena-worker увеличен до 8 MiB из-за крупных фиксированных NN/batch buffers.

Обязательный runtime-gate на целевом устройстве: одинаковые модели, seed и параметры при `pair_workers=1` и `pair_workers=4` должны дать одинаковые W/D/L, paired score и `Checksum результатов`; после этого измеряется ускорение.

---

## Историческое ревью v0.19.1

## Объём проверки

Сопоставлены исходники v0.16.0, v0.17.0, v0.18.0 и v0.19.0. Основной предмет ревью — изменения поиска/self-play, появившиеся после v0.17, результаты A/B на Android/Termux и состояние production-кода перед продолжением AlphaZero-цикла.

## Принятое архитектурное решение

Structural subtree reuse из v0.18/v0.19 удалён из production-кода. Каждый реальный ход снова получает свежий MCTS-граф и свежие N/W/Q-статистики. Между ходами сохраняется только точный `EvaluationCache` вместе с `PolicyArena`, пока не изменился `CacheEpoch` модели.

Это решение основано не на предположении, а на A/B с одинаковыми логическими играми и seed:

- `reuse=off`: 19 завершённых игр, 1282 samples, 7924 policy records, 476047 NN evaluations, 586.175 s;
- `reuse=on`: 19 завершённых игр, 1280 samples, 7887 policy records, 476643 NN evaluations, 609.534 s;
- игра `00000010` изменилась с `WhiteWin, 67 plies` на `Draw, 65 plies`;
- произошло 3 fallback-reset;
- structural reuse не уменьшил число NN evaluations.

Следовательно, retained tree не только не дал полезной экономии NN, но и перестал быть семантически эквивалентным fresh-tree self-play.

## Найденные дефекты rejected-пути v0.19

### 1. Fallback не был полным rollback

При переполнении retained arena граф и RNG восстанавливались, но `EvaluationCache`/`PolicyArena`, заполненные неудавшейся попыткой, оставались изменёнными. Для batched MCTS это наблюдаемое состояние: cache hit завершается синхронно, cache miss участвует в batch/virtual-visit scheduling. Поэтому повторный «fresh» поиск мог идти в другом порядке.

### 2. Retained NodeId переживал смену TT generation

`prepare_fresh_subtree_reuse()` инвалидировал TT generation, однако retained edge продолжал напрямую хранить старый `child: NodeId`. Если тот же `SearchKey` затем достигался новым путём, TT текущего поколения мог создать второй NodeId для того же состояния. Это нарушало обычное предположение о едином transposition node внутри активного графа.

### 3. Retained evaluation дублировал уже существующий безопасный механизм

В малом A/B почти все бывшие evaluation-cache hits превратились в retained-eval hits, но число NN evaluations практически не уменьшилось. Значит полезная cross-root экономия уже обеспечивается точным `EvaluationCache`; сохранять структуру MCTS ради неё не требуется.

### 4. Лишняя стоимость памяти

Поле `network_value` увеличивало `MctsNode` с 16 до 20 байт. При 32768 узлах это +131072 байта (128 KiB) только в node arena и худшая плотность кэша. После удаления эксперимента размер снова зафиксирован тестом как 16 байт.

## Что удалено

Из production-кода удалены:

- `SelfPlayConfig::subtree_reuse`;
- `RootVisitBaseline` и delta-visit accounting;
- `FreshSubtreeReusePreparation`;
- `NODE_RETAINED_EVAL`;
- retained `network_value`;
- `root_hint` и reuse-варианты search API;
- special fallback retry/RNG rollback для retained tree;
- retained-tree counters и CLI-флаг `0/1` в `nn_selfplay_shared`.

Старая команда v0.19 с лишним последним аргументом теперь завершается явной ошибкой, чтобы пользователь не получил молча другой режим работы.

## Что намеренно сохранено

Не удалялись самостоятельные диагностические/служебные инструменты только из-за отсутствия вызова из library-кода. `examples/*`, `inspect_*.py`, `export_model.py`, benchmark/smoke utilities являются отдельными CLI entry points. Обе bootstrap-модели также сохранены: `bootstrap_a2_v1.rdnn` активно используется NN-тестами и примерами, `bootstrap_v1.rdnn` нужен regression-тесту отказа от legacy architecture.

SIMD-функции с локальным `#[allow(unsafe_code)]` оставлены намеренно: это узко ограниченные `std::arch` wrappers. `clippy::too_many_arguments` оставлен только у fixed-buffer/hot-core API, где искусственное объединение аргументов ухудшило бы контракт памяти.

## Улучшение диагностики

Добавлен `SelfPlayStats`, не влияющий на search semantics и dataset:

- число поисков;
- успешные simulations;
- TT hit/miss;
- evaluation-cache hit/miss;
- root-edge visits.

`nn_selfplay_shared` теперь отдельно показывает:

1. конфигурацию запуска;
2. реальные исходы партий;
3. число опубликованных `.rdz`;
4. объём обучающих данных;
5. MCTS/TT/cache-статистику и её coverage;
6. NN batching/latency;
7. throughput;
8. итоговое объяснение, почему часть игр могла не попасть в replay.

Это исправляет старую неоднозначность отчёта: search cache hit/miss раньше суммировались только для успешно возвращённых self-play calls, а backend NN counters включали все запросы сервису, в том числе попытки, закончившиеся `AdjudicationRequired`. Теперь область покрытия search-метрик выводится явно.

## Новые/усиленные инварианты

Добавлен regression `fresh_graph_self_play_keeps_exact_per_root_budget_and_reuses_only_eval_cache`:

- 2 реальных хода;
- 16 simulations на root;
- ровно 32 успешные simulations;
- ровно 30 root-edge visits (по 15 для двух fresh roots);
- evaluation cache действительно получает hit между ходами.

Сохраняются существующие инварианты полного `Move(u64)`, exact SearchKey, draw/repetition state, fixed arenas, batch cleanup, NN conformance и canonical `perft(10) = 22_449_922`.

## Статическая чистка

В `src` после cleanup:

- нет production-символов rejected subtree reuse;
- нет `.unwrap()`; внутренние инварианты, где нужен panic, используют `expect()` с причиной;
- не найдено `TODO`, `FIXME` или `dead_code` suppressions;
- не найдено private free functions, встречающихся только в собственном объявлении;
- проверена сбалансированность delimiters всех Rust-файлов;
- проверены дубли полей в структурах.

Отдельные публичные API и CLI tools не удалялись автоматически по простому текстовому счётчику ссылок: такой способ не доказывает неиспользование внешним кодом.

## Ограничение проверки

В среде, где выполнялось это ревью, нет `cargo`, `rustc` и `rustfmt`. Поэтому статическая проверка не заменяет обязательный compile/test gate на Android/Termux.

Перед принятием v0.19.1 необходимо выполнить:

```bash
cargo test --release
cargo run --release --example perft -- 10
cargo run --release --example nn_backend_benchmark -- models/best_v3_a2.rdnn 20
cargo run --release --example nn_selfplay_shared -- \
  models/best_v3_a2.rdnn replay 4 800 256 2026092305 v0191_smoke 4 2 50
```

Последняя команда больше не принимает `subtree_reuse` `0/1`.
