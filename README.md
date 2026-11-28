# ML experiments

Small, single-GPU training experiments, run on the Vengeance PC (RTX 5090, 32 GB, Windows).

## Layout

| Path | What it is |
|---|---|
| `bench/gpu_bench.py` | Matmul TFLOPS per dtype and memory bandwidth, to sanity-check the card |
| `gpt/prepare.py` | Downloads and tokenises a dataset into `gpt/data/<name>/` |
| `gpt/train.py` | Single-file GPT trainer: bf16 autocast, flash attention (SDPA), fused AdamW, optional `torch.compile`, cosine LR, checkpoints, throughput/MFU and GPU temperature/power logging |
| `gpt/sample.py` | Generates text from a checkpoint |

Datasets and outputs (`<run>/ckpt.pt`, `log.jsonl`, `samples.txt`) go under `$MLEXP_ROOT/data` and `$MLEXP_ROOT/out` if `MLEXP_ROOT` is set, otherwise into `gpt/data` and `gpt/out` (git-ignored). On the Vengeance PC the repo sits in a OneDrive-synced folder, so `MLEXP_ROOT=D:\ml` keeps gigabytes of data and checkpoints out of OneDrive.

## Running (PowerShell)

```powershell
$env:MLEXP_ROOT = "D:\ml"     # or once, permanently: setx MLEXP_ROOT D:\ml
python bench\gpu_bench.py

cd gpt
python prepare.py shakespeare_char
python train.py --preset shakespeare_char
python sample.py --run_name shakespeare_char --num 3
```

TinyStories (needs `pip install tiktoken`; downloads ~2.2 GB of text):

```powershell
python prepare.py tinystories
python train.py --preset tinystories
python sample.py --run_name tinystories --prompt "Once upon a time, a little robot"
```

Any preset value can be overridden, e.g. `--max_iters 2000 --batch_size 32 --n_layer 12`. `--resume` continues from the run's checkpoint; Ctrl+C saves one.

If the GPU goes above 85 °C (`--max_gpu_temp`, 0 disables), training saves a checkpoint and exits with code 3; carry on with `--resume` once it has cooled. The temperature is checked at every eval and about every 10 seconds in between.

`torch.compile` is used automatically if Triton is installed (`triton-windows` on Windows) and falls back to eager mode if compilation fails. `--compile off` forces eager.

## Presets

| Preset | Model | Data | Length | Reference |
|---|---|---|---|---|
| `shakespeare_char` | 6 layers, 384 wide, 10.7M params, context 256 | 1M chars | 5,000 iters, 82M tokens | nanoGPT gets val loss ~1.47 |
| `tinystories` | 8 layers, 512 wide, 51M params (25M non-embedding), context 512 | 541M GPT-2 tokens (train), 5.5M (val) | 10,000 iters, 328M tokens | coherent short stories |

## Results

| Date | Run | Setup | Val loss | Time | Throughput | Notes |
|---|---|---|---|---|---|---|
| 2026-11-28 | `shakespeare_char` | eager, bf16 | 1.4669 (iter 1750) | 1.9 min | 1.38M tok/s, MFU 47% | Overfits after ~1,750 iters (val 1.68 at 5,000). GPU 60-70% busy, ~430 W, 68 °C max |
| 2026-11-28 | `shakespeare_compiled` | `torch.compile` (triton-windows 3.8), bf16 | 1.4540 (iter 1750) | 1.7 min | 1.55M tok/s, MFU 53% | +12% from compile. Model too small to fill the 5090 (~400 W of 575 W) |
| 2026-11-28 | `tinystories` | `torch.compile` (triton-windows 3.8), bf16 | 1.2458 (iter 10,000) | 14.9 min | 423k tok/s, MFU 67% | Val improved at every eval and was still falling at the end (-0.004 over the last 500 iters), so no overfitting and a longer run should help. GPU at its 575 W limit all run, ~93% busy, 79-80 °C from iter 3,000, 14.6 GiB. Samples are coherent short stories with occasional logic slips |

GPU benchmark (2026-11-28, torch 2.14.1+cu130): bf16 matmul 229.6 TFLOPS at 8192² (spec 209.5), fp16 218.8, tf32 113.7, fp32 68.4; device memory copy 1,519 GB/s (spec 1,792). The 4096² tf32 (24 TFLOPS) and fp16 (140) readings look like a benchmark warm-up artefact rather than the card.
