"""Train a small GPT from scratch on one GPU. Single file: model, data, training loop.

    python prepare.py shakespeare_char
    python train.py --preset shakespeare_char
    python train.py --preset tinystories --max_iters 2000 --compile on

Any preset value can be overridden on the command line (see --help).
Outputs go to <out>/<run_name>/ (gpt/out, or $MLEXP_ROOT/out if set): ckpt.pt (best val loss), log.jsonl, samples.txt.
If the GPU goes above --max_gpu_temp (default 85 C), training saves a checkpoint and exits with code 3;
continue later with --resume.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
# Datasets and outputs live under $MLEXP_ROOT (e.g. D:\ml) if set, else inside the repo (git-ignored).
# Keep them out of the repo when it sits in a synced folder such as OneDrive.
ROOT = os.environ.get("MLEXP_ROOT")
DATA_ROOT = os.path.join(ROOT, "data") if ROOT else os.path.join(HERE, "data")
OUT_ROOT = os.path.join(ROOT, "out") if ROOT else os.path.join(HERE, "out")

# ----------------------------------------------------------------------------- presets
PRESETS = {
    # ~10.7M params, char-level. Reference point: nanoGPT reaches val loss ~1.47 with this setup.
    "shakespeare_char": dict(
        dataset="shakespeare_char", n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.2,
        batch_size=64, grad_accum=1, lr=1e-3, min_lr=1e-4, warmup_iters=100, max_iters=5000,
        beta2=0.99, weight_decay=0.1, eval_interval=250, eval_iters=200, log_interval=50,
    ),
    # ~51M params (25M non-embedding), GPT-2 BPE. ~330M tokens at the default length.
    "tinystories": dict(
        dataset="tinystories", n_layer=8, n_head=8, n_embd=512, block_size=512, dropout=0.0,
        batch_size=64, grad_accum=1, lr=6e-4, min_lr=6e-5, warmup_iters=500, max_iters=10000,
        beta2=0.95, weight_decay=0.1, eval_interval=500, eval_iters=100, log_interval=50,
    ),
}


# ----------------------------------------------------------------------------- model
@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 65
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = False


class CausalSelfAttention(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        assert c.n_embd % c.n_head == 0
        self.qkv = nn.Linear(c.n_embd, 3 * c.n_embd, bias=c.bias)
        self.proj = nn.Linear(c.n_embd, c.n_embd, bias=c.bias)
        self.n_head = c.n_head
        self.dropout = c.dropout
        self.resid_drop = nn.Dropout(c.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(c.n_embd, 4 * c.n_embd, bias=c.bias)
        self.proj = nn.Linear(4 * c.n_embd, c.n_embd, bias=c.bias)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.n_embd, bias=c.bias)
        self.attn = CausalSelfAttention(c)
        self.ln2 = nn.LayerNorm(c.n_embd, bias=c.bias)
        self.mlp = MLP(c)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.config = c
        self.wte = nn.Embedding(c.vocab_size, c.n_embd)
        self.wpe = nn.Embedding(c.block_size, c.n_embd)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln_f = nn.LayerNorm(c.n_embd, bias=c.bias)
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying
        self.apply(self._init_weights)
        for name, p in self.named_parameters():  # scaled init for residual projections (GPT-2)
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())  # wte is counted once (tied with lm_head)
        return n - self.wpe.weight.numel() - self.wte.weight.numel() if non_embedding else n

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size, f"sequence length {T} > block_size {self.config.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        if targets is None:
            return self.lm_head(x[:, [-1], :]), None
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1), ignore_index=-1)
        return logits, loss

    def flops_per_token(self):
        """Training FLOPs per token (forward + backward), as in the PaLM paper appendix."""
        c = self.config
        n = self.num_params(non_embedding=False) - self.wpe.weight.numel()  # lm_head matmul counts, wpe lookup doesn't
        return 6 * n + 12 * c.n_layer * c.n_embd * c.block_size

    def make_optimizer(self, weight_decay, lr, betas, device_type):
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=(device_type == "cuda"))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            idx = torch.cat((idx, torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)), dim=1)
        return idx


# ----------------------------------------------------------------------------- helpers
def load_tokenizer(data_dir):
    """Return (encode, decode, vocab_size) for a prepared dataset."""
    with open(os.path.join(data_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    if meta["kind"] == "char":
        chars = meta["chars"]
        stoi = {ch: i for i, ch in enumerate(chars)}
        return (lambda s: [stoi[ch] for ch in s if ch in stoi]), (lambda ids: "".join(chars[i] for i in ids)), meta["vocab_size"]
    import tiktoken
    enc = tiktoken.get_encoding(meta["encoding"])
    return (lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})), enc.decode, meta["vocab_size"]


def gpu_stats():
    """Temperature / power / utilisation from nvidia-smi, or None if unavailable."""
    try:
        q = "temperature.gpu,power.draw,utilization.gpu,memory.used,clocks.sm"
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        t, p, u, m, c = (float(x) for x in out.split(","))
        return {"temp_c": t, "power_w": p, "util_pct": u, "mem_mib": m, "sm_mhz": c}
    except Exception:
        return None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(PRESETS), default="shakespeare_char")
    p.add_argument("--run_name", default=None, help="output folder name under the out folder (default: preset name)")
    p.add_argument("--resume", action="store_true", help="resume from out/<run_name>/ckpt.pt")
    p.add_argument("--compile", choices=["auto", "on", "off"], default="auto",
                   help="torch.compile: auto = use it if Triton is installed, fall back to eager on failure")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--peak_tflops", type=float, default=209.5,
                   help="peak dense BF16 TFLOPS for MFU; 209.5 is the RTX 5090 spec-sheet figure")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--sample_tokens", type=int, default=600, help="tokens to generate at the end (0 to skip)")
    p.add_argument("--max_gpu_temp", type=float, default=85.0,
                   help="save a checkpoint and stop (exit code 3) if the GPU goes above this many degrees C; 0 disables")
    # every preset key can be overridden
    for k, v in PRESETS["shakespeare_char"].items():
        p.add_argument(f"--{k}", type=type(v), default=None)
    a = p.parse_args()
    cfg = dict(PRESETS[a.preset])
    cfg.update({k: getattr(a, k) for k in cfg if getattr(a, k) is not None})
    for k in ("preset", "run_name", "resume", "compile", "dtype", "peak_tflops", "seed", "sample_tokens", "max_gpu_temp"):
        cfg[k] = getattr(a, k)
    cfg["run_name"] = cfg["run_name"] or a.preset
    return cfg


# ----------------------------------------------------------------------------- training
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles
    cfg = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: CUDA not available, running on CPU (only useful as a smoke test)")
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ptdtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg["dtype"]]
    ctx = nullcontext() if device == "cpu" or ptdtype == torch.float32 else torch.autocast(device, dtype=ptdtype)
    scaler = torch.amp.GradScaler(device, enabled=(ptdtype == torch.float16))

    data_dir = os.path.join(DATA_ROOT, cfg["dataset"])
    out_dir = os.path.join(OUT_ROOT, cfg["run_name"])
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(os.path.join(data_dir, "train.bin")):
        sys.exit(f"no data in {data_dir}; run: python prepare.py {cfg['dataset']}")
    encode, decode, vocab_size = load_tokenizer(data_dir)

    B, T = cfg["batch_size"], cfg["block_size"]

    def get_batch(split):
        # re-open the memmap each call: avoids a known memory growth issue with long-lived memmaps
        data = np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16, mode="r")
        ix = torch.randint(len(data) - T - 1, (B,))
        x = torch.from_numpy(np.stack([data[i:i + T].astype(np.int64) for i in ix]))
        y = torch.from_numpy(np.stack([data[i + 1:i + 1 + T].astype(np.int64) for i in ix]))
        if device == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x, y

    # model ------------------------------------------------------------------
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    ckpt = torch.load(ckpt_path, map_location=device) if cfg["resume"] else None
    padded_vocab = vocab_size if vocab_size < 1024 else ((vocab_size + 63) // 64) * 64  # tensor-core friendly
    mconf = GPTConfig(block_size=T, vocab_size=padded_vocab, n_layer=cfg["n_layer"], n_head=cfg["n_head"],
                      n_embd=cfg["n_embd"], dropout=cfg["dropout"])
    if ckpt:
        mconf = GPTConfig(**ckpt["model_config"])
    raw_model = GPT(mconf).to(device)
    if ckpt:
        raw_model.load_state_dict(ckpt["model"])
    optimizer = raw_model.make_optimizer(cfg["weight_decay"], cfg["lr"], (0.9, cfg["beta2"]), device)
    if ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    iter_num = ckpt["iter_num"] if ckpt else 0
    best_val = ckpt["best_val"] if ckpt else float("inf")
    del ckpt

    n_params = raw_model.num_params()
    tokens_per_iter = B * T * cfg["grad_accum"]
    flops_per_iter = raw_model.flops_per_token() * tokens_per_iter
    print(f"model: {n_params / 1e6:.2f}M non-embedding params ({raw_model.num_params(False) / 1e6:.2f}M total), "
          f"vocab {vocab_size} (padded {padded_vocab})")
    print(f"tokens/iter: {tokens_per_iter:,}; {cfg['max_iters']:,} iters = {tokens_per_iter * cfg['max_iters'] / 1e6:,.0f}M tokens")
    if device == "cuda":
        print(f"device: {torch.cuda.get_device_name(0)}, torch {torch.__version__}, CUDA {torch.version.cuda}, dtype {cfg['dtype']}")

    # torch.compile -------------------------------------------------------------
    model = raw_model
    compiled = False
    if device == "cuda" and cfg["compile"] != "off":
        try:
            import triton  # noqa: F401
            have_triton = True
        except ImportError:
            have_triton = False
        if have_triton or cfg["compile"] == "on":
            print("compiling model (first steps will be slow)...")
            model = torch.compile(raw_model)
            compiled = True
            try:  # warm-up pass so a compile failure falls back to eager instead of crashing
                X, Y = get_batch("train")
                with ctx:
                    _, loss = model(X, Y)
                loss.backward()
                optimizer.zero_grad(set_to_none=True)
            except Exception as e:
                if cfg["compile"] == "on":
                    raise
                print(f"torch.compile failed ({type(e).__name__}: {str(e).splitlines()[0][:200]}); using eager mode")
                model, compiled = raw_model, False
                optimizer.zero_grad(set_to_none=True)
        else:
            print("Triton not installed: running eager. (On Windows, `pip install triton-windows` enables torch.compile.)")

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ("train", "val"):
            losses = torch.zeros(cfg["eval_iters"])
            for k in range(cfg["eval_iters"]):
                X, Y = get_batch(split)
                with ctx:
                    _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    def get_lr(it):
        if it < cfg["warmup_iters"]:
            return cfg["lr"] * (it + 1) / (cfg["warmup_iters"] + 1)
        ratio = min(1.0, (it - cfg["warmup_iters"]) / max(1, cfg["max_iters"] - cfg["warmup_iters"]))
        return cfg["min_lr"] + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (cfg["lr"] - cfg["min_lr"])

    def save(tag=""):
        torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                    "model_config": asdict(mconf), "iter_num": iter_num, "best_val": best_val,
                    "config": cfg, "dataset": cfg["dataset"]}, ckpt_path)
        print(f"  saved checkpoint{tag} -> {ckpt_path}")

    log_f = open(os.path.join(out_dir, "log.jsonl"), "a", encoding="utf-8")

    def log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    log({"event": "start", "time": time.time(), "config": cfg, "compiled": compiled,
         "params_non_embedding": n_params, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"})

    # GPU temperature guard: checked at every eval and at most every TEMP_CHECK_S seconds in between
    TEMP_CHECK_S = 10
    last_temp_check = 0.0
    too_hot = None

    def check_temp(gs):
        nonlocal last_temp_check, too_hot
        last_temp_check = time.time()
        if gs and cfg["max_gpu_temp"] > 0 and gs["temp_c"] > cfg["max_gpu_temp"]:
            too_hot = gs
        return too_hot is not None

    # loop -----------------------------------------------------------------------
    model.train()
    X, Y = get_batch("train")
    t_start = time.time()
    t0 = time.time()
    tokens_since = 0
    window_t, window_tokens = time.time(), 0
    try:
        while iter_num <= cfg["max_iters"]:
            lr = get_lr(iter_num)
            for g in optimizer.param_groups:
                g["lr"] = lr

            if iter_num % cfg["eval_interval"] == 0 or iter_num == cfg["max_iters"]:
                losses = estimate_loss()
                gs = gpu_stats() if device == "cuda" else None
                gtxt = f" | GPU {gs['temp_c']:.0f}C {gs['power_w']:.0f}W {gs['util_pct']:.0f}%" if gs else ""
                print(f"eval {iter_num:>6}: train {losses['train']:.4f}, val {losses['val']:.4f}"
                      f" | {(time.time() - t_start) / 60:.1f} min{gtxt}")
                log({"event": "eval", "iter": iter_num, "train_loss": losses["train"], "val_loss": losses["val"],
                     "elapsed_s": time.time() - t_start, "gpu": gs})
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    if iter_num > 0:
                        save()
                if check_temp(gs):
                    break
                window_t, window_tokens = time.time(), 0  # don't count eval time in throughput
            if iter_num == cfg["max_iters"]:
                break

            for micro in range(cfg["grad_accum"]):
                with ctx:
                    _, loss = model(X, Y)
                    loss = loss / cfg["grad_accum"]
                X, Y = get_batch("train")  # prefetch next batch while the GPU works
                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            window_tokens += tokens_per_iter

            if iter_num % cfg["log_interval"] == 0:
                lossf = loss.item() * cfg["grad_accum"]  # .item() syncs, so timing below is real
                dt = time.time() - window_t
                tps = window_tokens / dt if dt > 0 and window_tokens else 0.0
                mfu = tps * raw_model.flops_per_token() / (cfg["peak_tflops"] * 1e12) if device == "cuda" else 0.0
                mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
                print(f"iter {iter_num:>6}: loss {lossf:.4f}, lr {lr:.2e}, {tps / 1e3:,.0f}k tok/s, "
                      f"MFU {mfu * 100:.1f}%, mem {mem:.1f} GiB")
                log({"event": "train", "iter": iter_num, "loss": lossf, "lr": lr, "tok_per_s": tps, "mfu": mfu,
                     "max_mem_gib": mem})
                window_t, window_tokens = time.time(), 0
                if time.time() - last_temp_check >= TEMP_CHECK_S and check_temp(gpu_stats()):
                    iter_num += 1
                    break
            iter_num += 1
    except KeyboardInterrupt:
        print("\ninterrupted - saving checkpoint")
        save(" (interrupted)")

    total = time.time() - t_start
    if too_hot:
        print(f"STOPPED: GPU at {too_hot['temp_c']:.0f}C is above the {cfg['max_gpu_temp']:.0f}C limit "
              f"(iter {iter_num}, {too_hot['power_w']:.0f}W). Let it cool, then continue with --resume.")
        save(" (GPU too hot)")
        log({"event": "too_hot", "iter": iter_num, "elapsed_s": total, "best_val": best_val, "gpu": too_hot})
        log_f.close()
        sys.exit(3)
    print(f"done: {iter_num} iters in {total / 60:.1f} min, best val loss {best_val:.4f}")
    log({"event": "end", "iter": iter_num, "elapsed_s": total, "best_val": best_val})

    # sample from the best checkpoint ------------------------------------------------
    if cfg["sample_tokens"] > 0 and os.path.exists(ckpt_path):
        raw_model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
        raw_model.eval()
        start = "\n" if cfg["dataset"] == "shakespeare_char" else "Once upon a time"
        idx = torch.tensor([encode(start)], dtype=torch.long, device=device)
        with ctx:
            text = decode(raw_model.generate(idx, cfg["sample_tokens"], temperature=0.8, top_k=200)[0].tolist())
        print("-" * 60 + "\n" + text + "\n" + "-" * 60)
        with open(os.path.join(out_dir, "samples.txt"), "a", encoding="utf-8") as f:
            f.write(f"=== iter {iter_num}, best val {best_val:.4f}\n{text}\n\n")
    log_f.close()


if __name__ == "__main__":
    main()
