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

`torch.compile` is used automatically if Triton is installed (`triton-windows` on Windows) and falls back to eager mode if compilation fails. `--compile off` forces eager.

## Presets

| Preset | Model | Data | Length | Reference |
|---|---|---|---|---|
| `shakespeare_char` | 6 layers, 384 wide, 10.7M params, context 256 | 1M chars | 5,000 iters, 82M tokens | nanoGPT gets val loss ~1.47 |
| `tinystories` | 8 layers, 512 wide, 51M params (25M non-embedding), context 512 | ~470M GPT-2 tokens | 10,000 iters, 328M tokens | coherent short stories |

## Results

| Date | Run | Setup | Val loss | Time | Throughput | Notes |
|---|---|---|---|---|---|---|
