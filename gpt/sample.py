"""Generate text from a trained checkpoint.

    python sample.py --run_name shakespeare_char
    python sample.py --run_name tinystories --prompt "Once upon a time, a dragon" --num 3
"""
import argparse
import os
import sys
from contextlib import nullcontext

import torch

from train import DATA_ROOT, GPT, GPTConfig, OUT_ROOT, load_tokenizer

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", default="shakespeare_char")
    p.add_argument("--prompt", default=None, help="default: newline for char models, 'Once upon a time' otherwise")
    p.add_argument("--num", type=int, default=1, help="number of samples")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=200)
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.seed is not None:
        torch.manual_seed(a.seed)
    ckpt = torch.load(os.path.join(OUT_ROOT, a.run_name, "ckpt.pt"), map_location=device)
    model = GPT(GPTConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    encode, decode, _ = load_tokenizer(os.path.join(DATA_ROOT, ckpt["dataset"]))
    prompt = a.prompt if a.prompt is not None else ("\n" if ckpt["dataset"] == "shakespeare_char" else "Once upon a time")
    ctx = torch.autocast(device, dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    print(f"checkpoint: iter {ckpt['iter_num']}, best val loss {ckpt['best_val']:.4f}")
    for i in range(a.num):
        idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
        with ctx:
            out = model.generate(idx, a.tokens, temperature=a.temperature, top_k=a.top_k)
        print(f"--- sample {i + 1}\n{decode(out[0].tolist())}\n")
