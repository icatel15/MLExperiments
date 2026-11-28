"""Download and tokenise a dataset into <data>/<name>/{train,val}.bin plus meta.json,
where <data> is $MLEXP_ROOT/data if MLEXP_ROOT is set, else gpt/data.

Tokens are stored as uint16, so any vocab under 65,536 fits.

    python prepare.py shakespeare_char        # ~1 MB, char-level, seconds
    python prepare.py tinystories             # ~2.2 GB text, GPT-2 BPE, needs tiktoken
    python prepare.py tinystories --max_train_mb 200   # smaller slice for a quick run
    python prepare.py tinystories --threads 6          # leave CPU free for a training run
"""
import argparse
import json
import os
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("MLEXP_ROOT")  # same rule as train.py
DATA = os.path.join(ROOT, "data") if ROOT else os.path.join(HERE, "data")


def download(url, path):
    if os.path.exists(path):
        print(f"already downloaded: {path}")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    print(f"downloading {url}")
    t0 = time.time()
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print(f"\r  {done / 1e6:,.1f} MB in {time.time() - t0:.0f}s" + " " * 20)
    os.replace(tmp, path)


def prep_shakespeare_char(_args):
    out = os.path.join(DATA, "shakespeare_char")
    src = os.path.join(out, "input.txt")
    download("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", src)
    with open(src, encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    n = len(text)
    splits = {"train": text[: int(n * 0.9)], "val": text[int(n * 0.9):]}
    for split, s in splits.items():
        ids = np.array([stoi[c] for c in s], dtype=np.uint16)
        ids.tofile(os.path.join(out, f"{split}.bin"))
        print(f"{split}: {len(ids):,} tokens")
    meta = {"kind": "char", "vocab_size": len(chars), "chars": "".join(chars)}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print(f"vocab size {len(chars)}; written to {out}")


def tokenise_stories(src, dst, enc, max_mb=None, chunk_mb=64, threads=None):
    """Stream a text file of stories separated by <|endoftext|> into a uint16 token file."""
    sep = "<|endoftext|>"
    eot = enc.eot_token
    limit = None if max_mb is None else int(max_mb * 1e6)
    n_tokens = n_stories = read = 0
    carry = ""
    t0 = time.time()
    with open(src, encoding="utf-8", errors="replace") as fin, open(dst + ".part", "wb") as fout:
        while True:
            block = fin.read(int(chunk_mb * 1_000_000))
            read += len(block)
            last = not block or (limit is not None and read >= limit)
            parts = (carry + block).split(sep)
            carry = "" if last else parts.pop()
            stories = [p.strip() for p in parts if p.strip()]
            if stories:
                batch = enc.encode_ordinary_batch(stories, num_threads=threads or os.cpu_count() or 4)
                for doc in batch:
                    doc.append(eot)
                ids = np.concatenate([np.asarray(doc, dtype=np.uint16) for doc in batch])
                ids.tofile(fout)
                n_tokens += len(ids)
                n_stories += len(stories)
                rate = read / 1e6 / max(time.time() - t0, 1e-6)
                print(f"\r  {read / 1e6:,.0f} MB read, {n_stories:,} stories, {n_tokens / 1e6:,.1f}M tokens ({rate:.0f} MB/s)",
                      end="", flush=True)
            if last:
                break
    os.replace(dst + ".part", dst)
    print()
    return n_tokens


def prep_tinystories(args):
    try:
        import tiktoken
    except ImportError:
        sys.exit("tinystories needs tiktoken: pip install tiktoken")
    out = os.path.join(DATA, "tinystories")
    base = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    files = {"val": "TinyStoriesV2-GPT4-valid.txt", "train": "TinyStoriesV2-GPT4-train.txt"}
    enc = tiktoken.get_encoding("gpt2")
    for split, name in files.items():
        src = os.path.join(out, name)
        download(base + name, src)
        print(f"tokenising {split}")
        max_mb = args.max_train_mb if split == "train" else None
        n = tokenise_stories(src, os.path.join(out, f"{split}.bin"), enc, max_mb=max_mb, threads=args.threads)
        print(f"{split}: {n:,} tokens")
    meta = {"kind": "tiktoken", "encoding": "gpt2", "vocab_size": enc.n_vocab}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print(f"written to {out}")


DATASETS = {"shakespeare_char": prep_shakespeare_char, "tinystories": prep_tinystories}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=sorted(DATASETS))
    p.add_argument("--max_train_mb", type=float, default=None, help="tinystories: only tokenise this many MB of training text")
    p.add_argument("--threads", type=int, default=None, help="tokeniser threads (default: all cores); lower it while a GPU run is going")
    a = p.parse_args()
    DATASETS[a.dataset](a)
