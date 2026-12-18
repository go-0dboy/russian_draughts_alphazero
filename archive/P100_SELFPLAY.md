# v0.21.0 — experimental Torch inference

The v0.20.0 test on homeneuron reported PyTorch 2.7.1+cu126, Tesla P100-PCIE-16GB (6.0), successful initial-position Rust/PyTorch comparison and CUDA backward. Synthetic FP32 forward results (positions/sec): 32=16271, 64=27260, 128=35926, 256=78923, 512=70535. These are repeated initial positions on GPU, not MCTS throughput.

Rust retains per-game search graphs, RNG, cache and legal-move generation. A single persistent Python process receives little-endian batches through stdin/stdout, checks model family/version/CRC during startup, scores only legal moves, and returns WDL and priors. No fallback to CPU silently occurs. Each MCTS client still requests up to 8 states; the shared service merges up to 256 across at most 32 clients. CPU remains unchanged when AZ_TORCH_DEVICE is absent. New Torch runs must use unique run IDs to avoid mixing data with CPU runs. A Torch failure propagates to self-play error detection. Use an external timeout to guard against a hung child or driver.

## homeneuron (from the root of v0.21.0)

Reuse the previously built draughts-p100:0.20 image. Docker builds the Rust executables inside a builder image. Keep the mounted data outside the repository.

```bash
sudo docker build -f Dockerfile.selfplay -t draughts-selfplay:0.21 .
sudo docker run --rm --gpus all -e AZ_TORCH_DEVICE=cuda draughts-selfplay:0.21
```

The smoke checks a batch of diverse game histories including both sides and tests concurrent routing from multiple clients, against the Rust CPU reference. Only after parity passes:

```bash
mkdir -p "$HOME/az-bench"
sudo docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -e AZ_TORCH_DEVICE=cuda -e AZ_TORCH_BATCH=128 \
  -v "$HOME/az-bench:/data" draughts-selfplay:0.21 \
  timeout 30m nn_selfplay_shared models/bootstrap_a2_v1.rdnn /data 32 200 256 20261217 gpu128 16 1 1000
```

CPU baseline (same seed and game count, separate run ID; four inference services):
```bash
sudo docker run --rm --user "$(id -u):$(id -g)" \
  -v "$HOME/az-bench:/data" draughts-selfplay:0.21 \
  timeout 30m nn_selfplay_shared models/bootstrap_a2_v1.rdnn /data 32 200 256 20261217 cpu 16 4 50
```

Report completed games, RDZ/hour, NN evaluations/sec, mean batch and errors. The experiments use an untrained bootstrap and 200 simulations for measurement, not production learning. The 16 workers can submit at most 128 positions at once; actual batch occupancy is likely lower. Sweep workers, coalescing delay and batch size after the first real measurement. FP32 remains the reference; no mixed precision, GPU arena or automatic model promotion is introduced here.
