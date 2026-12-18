# P100: исходный замер 0.35 — 18 декабря 2026

Источник — журнал реального сервера homeneuron, запуск
`bench_p100.sh 0.35`, каталог `20261218T162501Z-0.35-5092`.
Код main `f10f474076ebdec893c160bbab21cbdcb839c238` (0.35).
Tesla P100 PCIe 16 ГБ, драйвер 580.196.07, PyTorch 2.7.1+cu126, CUDA
внутри контейнера 12.6. SHA256 модели v2
`8749b18b04a454e582a6c7be4960db3a8aa47d4c4d72e3352ab3aeea37f69488`.
64 игры на конфигурацию, seed 20261217, 800 симуляций, максимум 256 ходов,
один Torch worker, окно объединения 1000 мкс. Генерации replay не затронуты.

## Корректность

- Проверены 984/984 исходных партии gen001 (легальность, траектории, CRC).
  Проверка checkpoint v2 и совпадения RDNN с его весами успешна.
- Rust/Torch CUDA parity: 32 позиции, 212 ходов.
- 256/256 пробных партий опубликованы, нет ошибок, лимитов, внешнего
  арбитража и доказанных исходов большой дороги в этом небольшом наборе.
- Прямой/обратный проход всех трёх размеров выполнен.
- Пробный реальный цикл v2→v3 ещё не выполнен на сервере.

## Самоигра

| Self-play workers | AZ_TORCH_BATCH | Время, с | Игр/ч | Позиций replay/с | NN/с | Средний пакет | Заполнение | Среднее время NN-сервиса, мс |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 128 | 178.978 | 1287.31 | 23.23 | 8099.19 | 80.21 | 62.7% | 8.742 |
| 16 | 256 | 181.465 | 1269.67 | 22.91 | 7988.20 | 80.19 | 31.3% | 8.851 |
| 24 | 256 | 157.836 | 1459.75 | 26.34 | 9184.27 | 125.95 | 49.2% | 12.507 |
| 32 | 256 | 145.255 | 1586.17 | 28.50 | 9919.22 | 145.79 | 56.9% | 13.409 |

В первых трёх запусках результаты W/D/L по цветам совпали
(22 победы белых, 19 ничьих, 23 победы чёрных, 4158 обучающих позиций).
При 32 потоках — 20/19/25 и 4140 позиций. Из-за меняющегося размера/порядка
батчей возможны численные различия и различия траектории MCTS. Это не
матч силы и не свидетельство дефекта генератора. Отдельно проверять
паритет на одном и том же фиксированном батче, а сравнение скорости —
по позициям/с, NN/с, распределению длин игр, доле публикаций.

32×256 — предварительный победитель по скорости replay, около +22.7% к
16×128. Повторить минимум три раза; 32×256 пока контрольная настройка.
При 32×256: 1 440 821 оценок NN, 9883 пакета, 51.6% cache hits NN,
TT 183 hits / 3 015 319 misses (0.0061%). Сумма времени NN-сервиса
около 132.52 с (91.2% стенового времени), однако это не загрузка GPU:
включены подготовка, IPC и CPU-обработка ответа. При текущей AZG1
входные плоскости занимают 10 496 байт на позицию, около 15.1 ГБ
на этот короткий прогон без учёта заголовков и ходов.

## Резидентный синтетический батч (реальные позиции, случайные веса)

50 шагов, 5 warmup, FP32 batch 256, 1534 хода, SHA256 батча
`500abb050b903b022aa830d40a68d1b1d2af45a1835038187064cc93dc0dc071`.

| Сеть | Параметры | Inference, поз./с | Training, поз./с | Пик allocated inference MiB | Пик allocated training MiB |
|---|---:|---:|---:|---:|---:|
| 6×64 | 494340 | 78414.93 | 16260.02 | 44.03 | 115.12 |
| 10×128 | 3047044 | 22942.73 | 9093.49 | 93.05 | 298.26 |
| 15×128 | 4522884 | 15945.14 | 6340.77 | 98.67 | 395.12 |

Это allocated tensor memory в PyTorch, не полный расход VRAM процесса.
10×128 медленнее в прямом проходе в 3.42 раза, 15×128 — в 4.92 раза.
Размер 6×64 остаётся рабочим до измерения силы на единицу времени.
Соотношение 78415/9919 = 7.9 характеризует разницу изолированного и
сквозного теста, **не процент загрузки P100**: средний размер пакета и
набор позиций различаются.

## Первый эксперимент — Python codec и профиль

Без изменения архитектуры, весов, PUCT/MCTS, AZG1 и сегментированного
softmax. Новый opt-in `AZ_TORCH_CODEC=vector` декодирует упакованные ходы
NumPy целыми массивами (включая canonical black rotation, capture mask и
все восемь метаданных); scalar остаётся контролем. Точное совпадение
признаков проверяется для пустого набора, обоих цветов, битов 0/31,
случайных packed moves и максимума 65536 ходов.

С `AZ_TORCH_PROFILE_EVERY=N` worker пишет отдельные JSON-интервалы в stderr:
read, decode, H2D, forward, D2H + WDL, CPU policy softmax, write. Read
включает ожидание дочитывания pipe. Rust encode, ожидание очереди и
простой до первого байта в этом профиле не измеряются. Для разметки GPU
добавляются синхронизации, поэтому профиль не используется для оценки
быстродействия unprofiled.

Сценарий `bench_inference_codec.sh` использует собранный образ 0.35
и read-only overlay Python из экспериментальной ветки. Rust binary,
checkpoint и данные не изменяются. В манифесте теста фиксируются commit,
image ID, хеши overlay и модели. Исходная редакция сценария тестировала scalar и vector
на 64 играх без профиля, затем оба режима с профилем. Сравнение
синтетической декодировки проводится на реально сохранённых ходах gen001.
`AZ_CODEC_REPEATS=3 AZ_CODEC_PROFILE_EVERY=0 bash bench_inference_codec.sh`
— повторное подтверждение без влияния профилирования. Принимать режим
только после проверки совпадения признаков, CUDA parity, отсутствия
ошибок и воспроизводимого улучшения сквозной скорости. Номер 0.35
на этапе эксперимента намеренно не повышается.

## Результат P100: codec scalar против vector (18.12.2026)

Серверный summary: `~/az-bench/20261218T164948Z-codec-7530/summary.json`.
64 игры, seed 20261217, 800 MCTS, 32 workers, 256 batch, candidate_v2.
Реальный набор ходов (256 позиций, 1534 хода), SHA256
`329ac442d9f2c3d1ed5ee7db050fa0c242ad342625c87db1e70c151eba74e1e6`.
200 итераций: 6.60326 -> 0.62504 мс на батч, 10.56x,
признаки совпадают точно.

| Без профилирования | scalar | vector |
|---|---:|---:|
| Стеновое время, с | 136.583 | 115.163 |
| Replay позиций | 4140 | 4140 |
| Replay позиций/с | 30.31 | 35.95 |
| NN позиций/с | 10549.07 | 12511.16 |
| Игр/ч | 1686.89 | 2000.64 |
| Средний сервис пакета, мс | 12.526 | 10.343 |
| Средний batch | 145.80 | 145.68 |
| Опубликовано игр | 64/64 | 64/64 |

Ускорение сквозного replay +18.6%; стеновое время -15.7%.
В обоих режимах без ошибок, лимитов и неопределённых исходов.
Один unprofiled pair, поэтому результат предварительный; нужны ещё
два seed. Выполнены также отдельные профилированные запуски.

| Стадия профиля (9500 батчей в каждом режиме), с | scalar | vector |
|---|---:|---:|
| read (включая ожидание pipe) | 16.638 | 19.496 |
| decode | 37.778 | 4.496 |
| H2D | 4.576 | 5.173 |
| forward | 33.060 | 34.464 |
| D2H + WDL | 0.993 | 1.202 |
| policy softmax | 14.808 | 18.259 |
| write | 0.139 | 0.168 |

Профиль vector: forward 41.4%, read 23.4%, CPU policy softmax 21.9%,
decode 5.4% от суммы измеренных стадий, не от GPU-utilization или wall.
Передано 15.18 ГБ AZG1 запросов. Decode ускорена в 8.4 раза в worker.
Следующий изолированный шаг — убрать Python-цикл по легальным спискам.

## Эксперимент 2.3a: segmented policy softmax

`AZ_TORCH_SOFTMAX=segmented` использует FP32 NumPy reduceat для отдельных
легальных списков и сохраняет нормализацию по каждой позиции, включая
пустые диапазоны. Скалярный оригинал оставался контролем и умолчанием до принятия;
новый порядок суммирования допускает малые FP32 различия, поэтому нужен
численный паритет (rtol=2e-6, atol=2e-7 для изолированного нормализатора,
плюс существующий Rust/Torch parity). Тесты: случайные и экстремальные
логиты, нулевые диапазоны, одиночный ход, максимально допустимый пакет,
суммы по диапазонам. Не изменяются policy target, обучение, поиск или AZG1.

Обновлённый `bench_inference_codec.sh` проверяет три режима:
scalar/scalar, vector/scalar, vector/segmented; отдельный профиль
vector/scalar и vector/segmented. В JSON записываются seed и обе настройки.
Микротест softmax использует синтетические FP32 логиты при реальных
длинах списков, а сквозной тест — реальные logits candidate_v2.
Не перестраивать Docker: используется тот же образ 0.35.

```bash
AZ_BENCH_SEED=20261218 AZ_CODEC_REPEATS=3 bash bench_inference_codec.sh
```

Принимаем каждый фактор по отдельности после трёх разносидовых измерений
без профиля, успешного parity и полной публикации. Только затем менять
default и переходить к compact IPC и оптимизации policy head.

## Подтверждение и принятие (18.12.2026)

Сервер: `~/az-bench/20261218T171012Z-codec-11018/summary.json`.
32 workers, 256 batch, 800 MCTS, 64 игры, одинаковая candidate_v2;
три seed (20261218, 20261219, 20261220) и ротация порядка. Микротест:
декодирование 6.30797 -> 0.631109 ms/batch (10.0x, точное совпадение);
softmax 1.88433 -> 0.0321559 ms/batch (58.6x, max abs 1.19209e-7).

| Seed | scalar replay/s | vector replay/s | segmented replay/s |
|---|---:|---:|---:|
| 20261218 | 30.34 | 37.83 | 39.09 |
| 20261219 | 30.57 | 36.91 | 39.30 |
| 20261220 | 31.59 | 37.00 | 39.06 |

| Объединённые 3 unprofiled запуска | scalar/scalar | vector/scalar | vector/segmented |
|---|---:|---:|---:|
| Секунды | 401.278 | 333.595 | 316.007 |
| Replay | 12375 | 12420 | 12371 |
| Replay/s | 30.839 | 37.231 | 39.148 |
| NN/s | 10667.22 | 12917.13 | 13542.95 |
| Опубликовано/час | 1704.55 | 2050.39 | 2164.51 |
| Опубликовано игр | 190/192 | 190/192 | 190/192 |

Все режимы: 0 ошибок, 0 truncation, одинаковые 2 adjudication по seed;
профили не входят в агрегат. Не опубликованные партии не размечаются.
Vector +20.73% replay/s; segmented дополнительно +5.15%; вместе
+26.94%. Незначительная разница траекторий поиска не является доказательством
изменения силы; проверка WDL/Policy и численного паритета обязательна.
Оба режима приняты, vector/segmented теперь умолчания; scalar сохраняется
для диагностического сравнения. Отдельная версия формата модели не нужна.

Профиль seed 20261218, 9000 батчей: policy softmax 17.549 -> 1.088 с
(22.07% -> 1.52% от суммы стадий); forward 33.684 с (47.07%), read
24.241 с (33.88%), decode 5.405 с (7.55%), H2D 5.654 с (7.90%), D2H/WDL
1.310 с. Request bytes 14.576 ГБ. Read включает ожидание pipe.
Следующий эксперимент — компактный IPC, сохраняющий 41 входную плоскость
без потерь. Не считать 33.88% прогнозом ускорения.

## Эксперимент 2.4: компактный IPC AZG2

Одна позиция AZG1: 41*64*4 = 10496 B state; AZG2: 32 canonical u32
битовых маски (8 histories, 4 piece planes) + 8 точных FP32 scalar
values = 160 B, т. е. 65.6x меньше state payload. Плоскость playable
mask восстанавливается по координатам; сторона и packed moves остаются
в прежнем заголовке. Rust формирует канонические маски напрямую, без
развёртывания dense tensor. Python одним массивом восстанавливает все
41 плоскость. Два magic протокола исключают нечаянное смешение режимов.
Никакого квантования весов/входа и перемены формата replay.
При 5.64 хода/позицию (из профиля) весь request примерно 10546 -> 210
байт на позицию, около 50x меньше, без учёта 4 B batch header.
Это расчёт размера, не обещание ускорения: expansion добавляет CPU работу,
передача на GPU и выходной тензор не меняются.

`AZ_TORCH_IPC=dense|compact` — два режима, dense был умолчанием до данных P100.
Проверки: битовое совпадение полного FP32 входа на синтетических масках
и Rust fixture (обе стороны, история, крайние поля, дамки, счётчики);
Rust/Torch parity отдельно на обоих режимах, повреждённые payload.
В профиле отдельно `state_expand`; request_bytes учитывает формат.
`bench_ipc.sh` экспортирует только Rust binaries из scratch target,
монтирует их и Python overlay в имеющийся CUDA образ 0.35. Нового тяжёлого
образа нет. Данные и модели read-only; измерения отдельно в az-bench.
Три парных seed, 64 игры, 32x256, 800 MCTS; затем два профиля.
Приёмка: точный input parity, WDL/policy parity, без технических ошибок,
воспроизводимый выигрыш replay/s, проверка доли опубликованных партий.
После подтверждения fast path можно удалить AZG1 как production формат;
пока он нужен как benchmark-контроль.

```bash
AZ_BENCH_SEED=20261221 AZ_IPC_REPEATS=3 bash bench_ipc.sh
```

## Подтверждение и принятие AZG2 (18.12.2026)

Сервер: `~/az-bench/20261218T174512Z-ipc-17509/summary.json`.
32 workers, 256 batch, candidate_v2, 800 MCTS; три одинаковых seed
20261221/22/23, по 64 игры. Оба режима vector/segmented.
Битовый Rust/Python fixture и CUDA parity — обязательные preflight
скрипта, пройдены до self-play. Три unprofiled пары:

| Seed | dense replay/s | compact replay/s |
|---|---:|---:|
| 20261221 | 38.07 | 55.90 |
| 20261222 | 40.88 | 59.41 |
| 20261223 | 40.22 | 59.28 |

| Сумма 3 запусков | dense | compact |
|---|---:|---:|
| Секунды | 305.787 | 208.607 |
| Replay | 12140 | 12136 |
| Replay/s | 39.701 | 58.176 |
| NN/s | 13614.31 | 19961.43 |
| Опубликовано/час | 2248.62 | 3296.15 |
| Опубликовано | 191/192 | 191/192 |

+46.54% replay/s, +46.62% NN/s, -31.78% wall time. 0 errors, 0
truncation, одинаковый 1 adjudication (seed 20261221), leaf_cutoffs
и proof_nodes совпали. Разница 4 replay-позиции не является измерением силы.
Суммарно 58.176 против 30.839 replay/s исходного scalar этапа
(разные seed, ориентировочно +88.65%). AZG2 принимаем как умолчание
Rust и Python, AZG1 — явный диагностический контроль (`AZ_TORCH_IPC=dense`).

Профиль seed 20261221, 9000 батчей: request_bytes 14634783767 ->
290055128 (50.46x меньше), read 23.982 -> 5.950 с.
Compact: forward 30.189 с / 52.41%, state_expand 11.667 с / 20.26%,
read 5.950 с / 10.33%, H2D 4.512 с / 7.83%, decode 3.400 с / 5.90%,
softmax 0.753 с / 1.31%. Проценты относятся к сумме измеренных стадий
(не CUDA utilization). Следующие опыты: перенести точное expansion на
GPU, затем разгрузить policy head. Измерять каждый фактор отдельно.

## Эксперимент 2.4b / 2.3b: GPU state expansion и indexed policy head

В 2x2 эксперименте фиксируем AZG2, vector codec, segmented softmax,
архитектуру, weights, MCTS и logical seed. Независимые факторы:

- `AZ_TORCH_EXPAND=host|device`: вместо восстановления 10496 B на CPU
  передаём 160 B int32 wire words на вычислительное устройство, там
  byte lookup table 256x16 восстанавливает 32 piece planes, implicit
  playable plane и 8 точных FP32 скаляров через reinterpret/view.
  Проверка всех 41 planes побитно, включая Rust fixture, оба цвета,
  нулевые/максимальные битовые маски и знак нуля.
- `AZ_TORCH_HEAD=dense|indexed`: reference с копией [M,C,32] против
  прямого gather from/to из [B,32,C] и exact capture pooling через
  embedding_bag с owner*32+square, offsets и пустыми bags.
  Не меняется legal mask, one-hot, meta, global features, параметры
  FC и policy loss. Допускается малое отличие порядка FP32 суммы.
  Проверка logits и градиентов всех параметров на 6x64 и 10x128,
  mixed captures, quiet-only и empty legal lists; CPU и CUDA.
  Training по умолчанию использует исходный head, пока не проверена
  скорость обучения и численная устойчивость на реальном replay.

| Режим | State expansion | Policy head |
|---|---|---|
| control | host | dense |
| device | device | dense |
| indexed | host | indexed |
| both | device | indexed |

Все четыре режима: CUDA Rust/Torch parity на candidate_v2 перед
self-play, 3 matched seed, 64 games, 32x256, 800 MCTS; затем по
одному профилю. Отдельно измеряем device_expand, H2D, decode и forward.
Сопоставляем replay/s, NN/s, долю публикаций, технические ошибки,
пики PyTorch allocated/reserved GPU memory (cumulative process peak);
не принимаем только по синтетике. Умолчания host/dense до результатов.
Не переносим новый head в production trainer в этом эксперименте.

```bash
AZ_BENCH_SEED=20261224 AZ_FORWARD_REPEATS=3 bash bench_forward.sh \
  "$HOME/az-bench/20261218T174512Z-ipc-17509/bin"
```

Двоичные файлы предыдущего IPC теста можно использовать только
после проверки commit и SHA256; compact задаётся явно. Если они
отсутствуют, запуск без аргумента соберёт только Rust binaries.
Образ draughts-selfplay:0.35 и данные обучения не изменяются.

## Подтверждение и принятие device expansion (18.12.2026)

Сервер: `~/az-bench/20261218T182432Z-forward-23294/summary.json`.
Полный скрипт четырёх вариантов и indexed head сохранены в ветке
`experiment/p100-indexed-reference` (commit 0604860bf9f90097590cad8151310c79919e23b0).
Все CUDA preflight пройдены: Rust fixture, device tensor byte parity,
logits/gradients (6x64, 10x128), Rust/Torch parity на candidate_v2.
Три matched seed 20261224/25/26, 64 games, 32x256, 800 MCTS.
Unprofiled:

| Seed | control replay/s | device | indexed | both |
|---|---:|---:|---:|---:|
| 20261224 | 54.16 | 61.74 | 51.62 | 62.09 |
| 20261225 | 62.30 | 73.25 | 61.08 | 72.96 |
| 20261226 | 57.52 | 69.16 | 57.67 | 67.00 |

| Суммы 3 запусков | control | device | indexed | both |
|---|---:|---:|---:|---:|
| seconds | 220.483 | 186.934 | 223.530 | 188.465 |
| replay | 12752 | 12671 | 12646 | 12646 |
| replay/s | 57.837 | 67.783 | 56.574 | 67.100 |
| NN/s | 20077.65 | 23491.11 | 19570.16 | 23212.17 |
| published/hour | 3118.61 | 3678.30 | 3076.10 | 3648.42 |
| published | 191/192 | 191/192 | 191/192 | 191/192 |

0 errors/truncation, одинаковый 1 adjudication (seed 20261224),
leaf_cutoffs/proof_nodes совпали. Device +17.20% replay/s;
indexed -2.18%; both -1.01% относительно device. Различия траекторий
при floating-point batching не являются измерением силы. Текущее
решение: device expansion по умолчанию для CUDA/compact, host для CPU
и dense IPC. Host явный контроль. Indexed head **не входит** в main:
в профиле forward уменьшилось 33.410 -> 31.403 с, decode (в том числе
формирование индексов) выросло 3.651 -> 6.216 с. Пики allocated
48.240 -> 44.694 MiB при host/indexed, device/both 43.547 MiB против
48.033 MiB device; экономия недостаточна для текущего 6x64.
Вернуться к indexed только при сравнении больших сетей и тренировки.

Profile seed 20261224, 10000 batches: control host expansion 12.253 с
+ H2D 5.022 с; device host expansion 0.022 с + H2D 2.854 с +
device_expand 2.865 с (вместе 17.274 -> 5.742 с).
Device profile forward 32.889 с (64.26% измеренного времени).
57.837 -> 67.783 replay/s; против 30.839 исходного этапа (разные seed)
ориентировочно +119.80%. Переходим к 2.2: размеры TT / NN cache и
арен, строгий benchmark с hit/miss и памятью. Не менять PUCT, noise,
temperature, adjudication, формат replay или веса.

## Эксперимент 2.2a: объём TT и NN-кэша

Только размеры caller-owned storage меняются. Текущий TT 16384 buckets
(65536 entries) при 800 simulations/поз. и исторически очень низкой доле
попаданий. Проверяем 1024 buckets (4096 entries, 16x меньше);
не отключаем транспозиции, exact SearchKey, graph generation и
обработку циклов сохраняем. NN cache 8192 vs 32768 buckets, 4x больше,
может снизить вытеснения и фактические NN-оценки на позицию.
Policy arena фиксирована 524288 f32 во всех режимах, пока не измерим
capacity resets; node/edge capacities 32768/262144 неизменны.

| Режим | TT buckets | Eval buckets | Policy values |
|---|---:|---:|---:|
| control | 16384 | 8192 | 524288 |
| smalltt | 1024 | 8192 | 524288 |
| largecache | 16384 | 32768 | 524288 |
| both | 1024 | 32768 | 524288 |

Добавлены validated environment AZ_MCTS_TT_BUCKETS,
AZ_MCTS_EVAL_BUCKETS, AZ_MCTS_POLICY_VALUES, новые размеры сохраняются
в worker/run.meta (не продолжать прежний run после смены storage).
Умолчания старые. Новая lifetime диагностика не влияет на решение:
TT/NN replacements, policy-capacity resets, пики заполнения node/edge/
policy arena (max per worker), фиксированные байты 5 буферов на worker,
Linux VmHWM Rust процесса (не Python child), плюс существующие hit/miss,
searches/simulations/root visits и stats_games. Counters lifetime
включают все попытки; hit/miss из SelfPlayResult могут не включать
adjudication/technical failures. Не сравнивать необработанные totals
без учёта числа replay/симуляций.

CPU deterministic guard: 800 симуляций, UniformEvaluator, 4 последовательно
сыгранных root, проверка decision, root value и каждого root edge
(mv, prior, visits, value_sum) на всех 4 режимах. Не доказательство
силы, проверка отсутствия регрессии контролируемого случая.
Проверить также Rust perft, tests, CUDA exact input и network parity.

Три matched seed 20261227–29, 64 games, 32x256, 800 MCTS; фиксированы
candidate_v2, policy, GPU expand, IPC, temperatures, PUCT. Сравнение
replay/s, NN-оценок на replay-позицию, hit rates, evictions, RSS,
capacity errors, доля публикаций. Не принимать снижение TT, если
теряется существенная доля полезных hits или детерминированная проверка
не проходит. При необходимости отдельный тест силы. Уменьшение
node/edge arena или изменение policy capacity — следующий эксперимент
только при наличии измеренного основания.

```bash
AZ_BENCH_SEED=20261227 AZ_STORAGE_REPEATS=3 bash bench_storage.sh
```

Dockerfile.storage экспортирует только Rust binaries после
deterministic guard; существующий CUDA образ монтируется read-only
overlay. Без пересборки PyTorch/CUDA. По умолчанию 12 unprofiled
блоков — все необходимые storage counters уже есть;
AZ_STORAGE_PROFILE_EVERY=500 добавляет отдельно профилируемые блоки.

### Результаты 2.2a (18.12.2026, P100)

Все 768/768 партий опубликованы, ошибок, truncation и adjudication нет.
Агрегаты по трём matched seeds (total positions / total elapsed):

| Mode | Replay | Seconds | Replay/s | NN/replay | Eval hit % | Eval evictions | Peak Rust RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 12458 | 188.226 | 66.186 | 340.806 | 52.200 | 479582 | 495.78 |
| smalltt | 12509 | 184.896 | 67.654 | 341.633 | 52.101 | 489322 | 360.56 |
| largecache | 12500 | 185.581 | 67.356 | 341.346 | 52.130 | 11374 | 759.83 |
| both | 12523 | 184.653 | 67.819 | 341.689 | 52.116 | 11397 | 624.92 |

Smalltt +2.22% replay/s, -27.27% peak Rust RSS; per-seed replay/s
65.21/70.84/63.18 control vs 70.19/71.16/62.26 smalltt.
TT hits 891 vs 885 (~0.01%), replacements 0 vs 15911.
Largecache ~42x fewer evictions, but hit rate and NN/replay do not
improve, RSS +53.26%; both +2.47% replay/s and +26.05% RSS, not warranted.
No policy-capacity resets in any run. Maximum nodes 800, edges 9819,
policy values 325851 (of 524288).

Decision: merge configuration/telemetry and guarded benchmark. Keep
16384/8192/524288 as general defaults: the modest speed difference is
not consistent across seeds; shrinking a TT can change graph sharing
and these timing data do not establish equal strength. For explicit
800-simulation memory-constrained runs, use AZ_MCTS_TT_BUCKETS=1024;
repeat strength/capacity checks before changing defaults or using it
at a different budget. No benefit demonstrated from larger NN cache.
Do not reduce node/edge/policy capacity from observed maxima alone:
rare positions and larger simulation budgets can need more space.
Next experiment: training loader/compute profiling, then measured
replay optimization (2.5), not further storage tuning.

## Эксперимент 2.5a: загрузка replay и обучение

Профилируем фактические градиентные шаги FP32 на frozen candidate_v2,
а не только inference. Используем существующий Rust legal validator,
CRC/semantic preflight, стабильное game-level разделение 90/10,
неизменяемый replay window. Для каждого seed один набор индексов без
replacement, одинаковый во всех режимах, с одинаковой начальной
моделью и свежим AdamW. No promotion/export/checkpoint.

| Codec | DataLoader workers |
|---|---:|
| scalar reference | 0 |
| vector batch planes | 0 |
| scalar reference | 4 |
| vector batch planes | 4 |

Batch 256, warmup 4, timed 64, seeds 20261230–32. Векторный путь
откладывает построение state до collate, восстанавливает все 41 planes
через NumPy bit operations над batch; move decoder и ragged policy
сохраняются. CPU synthetic exact parity включая градиенты,
реальный replay smoke (все четыре режима) в CI; real data tensor
parity первых двух batches каждого seed на сервере. Тренировка
использует оригинальные loss/gradient clipping/optimizer/metrics;
production train.py не переключён на новый путь.

Отчёт: samples/s, wall seconds, loader wait, training step,
startup/warmup, peak CUDA allocated/reserved, loss, хеш sampling order,
model/replay identity. Стадии перекрываются при workers>0, поэтому
loader wait не равен суммарному CPU времени декодирования. GPU floating
point training может быть недетерминированным; exact parity проверяется
на входных тензорах и CPU, а не бит-в-бит по итоговым CUDA весам.

```bash
AZ_BENCH_SEED=20261230 AZ_TRAIN_REPEATS=3 bash bench_training.sh
```

По умолчанию read-only ~/az-training/replay/run_gen001; при необходимости
AZ_TRAIN_REPLAY указывает на другой завершённый **training** replay
(не az-bench). Если train sample count недостаточен, снизить
AZ_TRAIN_STEPS. Образ draughts-selfplay:0.35 переиспользуется,
новые Python modules монтируются read-only; GPU monitor и summary
лежат исключительно в ~/az-bench. Никакая модель не публикуется.

### Результаты 2.5a (18.12.2026)

P100 CUDA 12.6 / Torch 2.7.1, candidate_v2 SHA256
8749b18b04a454e582a6c7be4960db3a8aa47d4c4d72e3352ab3aeea37f69488.
984 games, 873 train / 111 val shards, 46865 / 5953 samples,
preflight 2.944 s. Replay SHA256
80d88d774db3e187fd4004f3ebb93f822113be3bb5382104ebffca4c2fffd895.
Legal trajectories, exact state/collate/CPU loss and gradient parity OK.
Per-seed index hashes identical across all four modes. Each row 49152
timed samples (3x64x256), total seconds aggregated before throughput.

| Codec | Workers | Seconds | Samples/s | Loader wait s (%) | Train step s | Startup/warmup s |
|---|---:|---:|---:|---:|---:|---:|
| scalar | 0 | 79.553 | 617.853 | 75.643 (95.08%) | 3.910 | 5.830 |
| scalar | 4 | 19.493 | 2521.542 | 14.397 (73.86%) | 5.095 | 2.359 |
| vector | 0 | 13.449 | 3654.761 | 9.625 (71.57%) | 3.824 | 0.911 |
| vector | 4 | 6.233 | 7885.691 | 0.126 (2.02%) | 6.106 | 1.113 |

Peak CUDA allocated ~117.12 MiB across modes. Combined speedup 12.76x
on timed steps; including startup/warmup (same positions) ~11.62x.
Maximum within-seed range value loss 0.0001873, policy loss 0.0000190;
CUDA reductions are not bitwise deterministic, not evidence of strength
difference. Only throughput measured, not whole selfplay+training cycle.
Accept vector default and CUDA 4 loader workers, one main Torch CPU
thread; CPU 0 workers. Train/validation both select the correct collate,
same replay identity, sampler, checkpoint lineage, metrics, optimizer.
Manual override --replay-codec scalar|vector --num-workers N
--torch-threads N. Checkpoint records replay_loader; deploy/service
--shm-size=1g for safe worker prefetch, no preallocation. No RDZ change.
Next 2.6: measured precision / memory layout before further architecture
comparison; FP32 stays default until parity and full search tests.

## Эксперимент 2.6a: precision / memory layout, resident модель

Одна замороженная candidate_v2 (6x64), 8 независимых batch по 256
реальных train samples на seed (3 seeds 20261233–35), одинаковый
отбор и порядок, фиксированный split. CRC, legality, модель и replay
SHA проверяются. Данные уже на GPU, чтобы исключить loader, IPC,
D2H и CPU policy softmax из замера. 8 warmup, 120 timed inference
(модель, FP32 WDL softmax, FP32 policy logits), 64 training steps
с AdamW, двумя FP32 losses, clipping и проверкой конечности.

| Режим | Convolution memory format | Precision |
|---|---|---|
| fp32-nchw | contiguous | FP32 |
| fp32-nhwc | channels_last | FP32 |
| amp-nchw | contiguous | autocast FP16 |
| amp-nhwc | channels_last | autocast FP16 |

AMP weights/optimizer FP32, forward autocast FP16, probability/loss
FP32, GradScaler init 1024. Overflow/nonfinite gradients отвергают
training mode; не считать skipped steps ускорением. Layout conversion
включён в измерение, cuDNN benchmark=False во всех режимах.
Сравниваем с FP32/NCHW на тех же inputs: заранее выбранный guard
макс. |WDL/policy probability diff| <=0.005, mean policy KL <=0.001,
нет top1 flips с reference margin >=0.02, initial gradient relative
L2 <=0.02 и loss abs <=0.01 для training. Отдельно p99, все top1 flips,
количество clear choices; no NaN/Inf. Guards — screening, не
доказательство равной силы и не результат настоящей самоигры.
Выходы JSON: inference/training throughput and memory, parity,
errors раздельно, seed/sample SHA. CI проверяет оба FP32 layouts
на CPU и реальном replay; CUDA/AMP измеряется только на P100.
После pass и воспроизводимого ускорения проверять выбранный режим
через actual shared NN + MCTS с matched seeds, затем strength test
перед изменением FP32 production defaults.

```bash
bash bench_precision.sh
```

Reuse draughts-selfplay:0.35, read-only replay/model/python overlay;
summary.json в ~/az-bench. Ни checkpoint, ни .rdnn не публикуются.

### Результаты 2.6a (18.12.2026)

3 matched seeds, 6144 sampled positions, 92160 timed inference and
49152 timed training samples per mode. All numeric guards passed,
indices hashes matched, all 984 games legal. CUDA 12.6 / Torch 2.7.1.
Same frozen candidate_v2 and gen001 hashes as 2.5a.

| Mode | Resident inference/s | Resident train/s | Peak allocated train MiB |
|---|---:|---:|---:|
| fp32-nchw | 83411.203 | 11851.341 | 136.091 |
| fp32-nhwc | 43424.037 | 11914.793 | 187.850 |
| amp-nchw | 66476.114 | 10719.004 | 98.509 |
| amp-nhwc | 79587.988 | 10207.618 | 98.509 |

AMP max WDL error 0.0004855, policy 0.000213, max relative
initial gradient L2 0.003692, no clear top1 flips out of 754
(clear reference margin >=0.02); total top1 flips 21 (AMP NCHW)
and 18 (AMP NHWC), FP32 NHWC 1. All training modes finite,
loss scale remained 1024 for AMP. No evidence that small numerical
error implies equivalent playing strength. FP32 NHWC inference -47.94%,
training +0.54%; AMP NCHW inference -20.30%/training -9.55%;
AMP NHWC inference -4.58%/training -13.87%. FP16 memory saving
~37.6 MiB in training is not a constraint on P100 16GB.

Decision: keep FP32 NCHW (unchanged production). Do not spend full
MCTS benchmark on slower modes for 6x64; rerun screening with larger
selected architectures/other GPU later. cuDNN autotune is a separate
unmeasured factor; variable batch shapes in self-play require caution.
Close 2.6a; merge benchmark and recorded results, not any precision
changes. Next: architecture screen using same game-level replay split,
equal sample budgets and fresh initialization over multiple seeds.

## Experiment 4.1a: architecture screening (research, no RDNN change)

Fixed gen001 train/validation game-level split 90/10, CRC and Rust legal
validation, use only replay WDL and MCTS policy targets. Fresh random
initialization for every model, three matched seeds (20261236–38),
3 complete epochs, batch 256, FP32/NCHW, AdamW LR 0.001, wd 0.0001,
grad clipping 5, vector codec + 4 CUDA workers, one main Torch thread.
Each epoch uses the same explicit permutation of the exact train indices
for every architecture with that seed; hashes recorded. Validation
identical across candidates. Do not initialize v2 (already trained on
this replay; its earlier split is different). Not an independent holdout
for v2 and not final evidence of playing strength.

| Model | Blocks | Channels | SE reduction | Parameters approx |
|---|---:|---:|---:|---:|
| 6x64 control | 6 | 64 | - | 494340 |
| 4x64 | 4 | 64 | - | 346628 |
| 6x64-se | 6 | 64 | 8 | 500916 |
| 8x64 | 8 | 64 | - | 642052 |
| 8x96 | 8 | 96 | - | 1401924 |
| 8x96-se | 8 | 96 | 8 | 1421220 |

ResearchNet reuses actual legal move scoring and WDL head without
production RDNN changes. SE squeeze averages 32 playable cells of
the residual branch, excitation C/8 hidden units, 2*sigmoid gate.
For each SE pair common weights copied from matching freshly seeded plain
network, zero final gate layer gives exact initial identity (CI test).
No BN, attention, classical-engine targets, board policy simplification,
or additional labels. Different widths/depths use same initialization
procedure, not falsely claimed equal random tensors. Optional sizes
10x96/10x128/15x128 via --architectures; do not jump to larger by default.

Report initial and per-epoch validation WDL CE/accuracy/Brier/
confidence ECE, policy CE/top1 and nonforced CE/KL/top1 against MCTS
visit distribution (ties handled as in trainer), counts, train
samples/s, equal samples and steps, end-to-end train+val elapsed, peak
VRAM, resident forward/WDL softmax/logits throughput on 4 fixed
train batches (not full MCTS). The scratch probe is kept resident
during training, so memory includes it in every candidate.
Export only research-only `architecture-research-v1` final equal-budget
.pt files (hash recorded; no RDNN/checkpoint promotion) to isolated
~/az-bench/.../research-weights. Retain to avoid repeating screening;
do not load them into production auto_train as normal checkpoints.

```bash
bash bench_architectures.sh
```

3 seeds x 6 architectures = 18 runs; 3 epochs each. Optional
AZ_ARCH_EPOCHS, AZ_ARCH_REPEATS, --architectures, --samples-per-epoch;
shortened runs are exploratory only. Compare seed-paired learning
curves and compute costs, not single final validation number.
Next: shortlist, implement actual RDNN/Rust parity for selected
architecture(s), paired arena using equal search and equal wall-clock
budgets and self-play cycles. No design is champion from screening alone.

### 4.1a result (Tesla P100, 2026-12-18)

Source: `~/az-bench/20261218T201708Z-architecture-41114/summary.json`.
Replay SHA256 `80d88d774db3e187fd4004f3ebb93f822113be3bb5382104ebffca4c2fffd895`.
18/18 runs, all 552 optimizer steps and 140595 training samples per run;
same index SHA256 on each corresponding seed/epoch. 46865 train samples
(873 shards), 5953 validation samples (111 shards, 4622 nonforced),
FP32/NCHW, matched seeds 20261236–38. Plain/SE initial losses match
within 1e-8, consistent with the identity gate (floating-point reduction).

Means of three equal-budget final models (not chosen best validation epoch):

| Architecture | Params | Val loss | WDL CE | WDL acc | Nonforced KL | Nonforced top1 | Brier | Train/s | Resident NN/s | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6x64 | 494340 | 2.187451 | .767021 | .647741 | .144058 | .234170 | .450935 | 7477 | 83898 | 131.00 |
| 4x64 | 346628 | 2.179261 | .759654 | .657260 | .142999 | .235035 | .446743 | 9445 | 111890 | 112.96 |
| 6x64-SE | 500916 | 2.189920 | .769767 | .648189 | .143702 | .232728 | .452736 | 6198 | 59036 | 155.92 |
| 8x64 | 642052 | 2.182223 | .762133 | .654124 | .143620 | .236045 | .447967 | 6741 | 67072 | 148.35 |
| 8x96 | 1401924 | 2.199674 | .779771 | .646453 | .143380 | .235252 | .458528 | 6234 | 36830 | 269.28 |
| 8x96-SE | 1421220 | 2.186492 | .766675 | .651716 | .143270 | .235612 | .450978 | 4791 | 31825 | 319.26 |

4x64 vs 6x64 final loss difference by seed -0.018247, +0.000137,
-0.006459; nonforced KL lower in all three seeds. WDL confidence ECE
worse on average (.02558 vs .01909). No statistical superiority or
playing-strength claim. 4x64 has 29.88% fewer weights, +26.32% train/s,
+33.36% resident NN/s; no reason to implement SE now. No evidence that
more capacity cannot help with future larger/more diverse replay.
Policy remains weak (23–24% top1 among nonforced moves) and requires
improved targets via stronger selfplay, not classical-engine labels.
Keep 6x64 production baseline and champion, shortlist 4x64 only;
defer 8x64, SE and larger architectures until a larger replay.

### 4.1b: compact RDNN and full-engine screen

Add plain 4x64 to RDNN format v2 whitelist via existing specialized kernel,
same semantic state/move schemas and heads. Default 6x64 unchanged.
No changes to production weights. Export only the exact six final
research checkpoints (4x64/6x64 x three seeds) after checking SHA256,
training budget, sample order and metadata in screen summary. Export
separate research family RDZEXP01 with unique versions and exact roundtrip;
the existing production trainer must reject this family as parent. The
screen checkpoints are not optimizer checkpoints. CPU/CUDA parity on
32 history positions incl. distinct captures and promotion, batched and
shared, for each exported model before any match.

```bash
bash bench_architecture_arena.sh "$HOME/az-bench/20261218T201708Z-architecture-41114"
```

Build only Rust binary export (existing CUDA runtime image 0.35 mounted
with matching Python code). 48 paired openings per seed, 800 MCTS
simulations/ply, both colors, 4 random opening plies, noise disabled in
arena, 32 workers, 2 inference services (one per model). 32 selfplay
games/model/seed, 800 simulations, 32 workers and one NN service,
alternating model order and matched selfplay seeds, fixed optimized
NN protocol and MCTS storage. Reports aggregate pentanomial, per-seed
scores, missing-pair worst-case and conservative fixed-test range,
published positions/s and NN/s. All replay isolated. No production
checkpoint update. Equals simulation budget, **not** per-move time
budget. Actual wall-clock speed is measured separately; equal-compute
learning cycles or time-limited arena to follow, not infer from
resident throughput alone. Use larger matched tests if inconclusive.
