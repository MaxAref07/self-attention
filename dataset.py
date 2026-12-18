import os

import numpy as np
import torch

from datasets import load_dataset

from tokenizer import BaseTokenizer


def download_tinystories(train_count=100000, val_count=5000):
    if not os.path.exists("data/tinystories_train_100k.txt"):
        os.makedirs("data", exist_ok=True)
        with open("data/tinystories_train_100k.txt", "w", encoding="utf-8") as f:
            ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
            for row in ds.take(train_count):
                f.write(row["text"].strip() + "\n<|endoftext|>\n")
    if not os.path.exists("data/tinystories_val_5k.txt"):
        os.makedirs("data", exist_ok=True)
        with open("data/tinystories_val_5k.txt", "w", encoding="utf-8") as f:
            ds = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
            for row in ds.take(val_count):
                f.write(row["text"].strip() + "\n<|endoftext|>\n")

def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def load_or_encode_tokens(text_path, tokenizer: BaseTokenizer, cache_path=None):
    assert tokenizer.vocab_size <= 65535

    if cache_path and os.path.exists(cache_path):
        tokens = np.memmap(cache_path, dtype=np.uint16, mode="r")
        print(f"Encoded tokens loaded from cache: {cache_path} ({len(tokens):,} tokens)")
        return tokens

    text = load_text(text_path)
    tokens = np.array(tokenizer.encode(text), dtype=np.uint16)

    if cache_path:
        parent = os.path.dirname(cache_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tokens.tofile(cache_path)
        print(f"Encoded {len(tokens):,} tokens and cached to {cache_path}")

    return tokens

def train_val_split(tokens, train_ratio=0.9):
    split_idx = int(train_ratio * len(tokens))
    return tokens[:split_idx], tokens[split_idx:]

def get_batch(data, batch_size, block_size, device=None):
    indices = torch.randint(len(data) - block_size, (batch_size,))
    xs = torch.stack([torch.from_numpy(data[i: i + block_size].astype(np.int64)) for i in indices])
    ys = torch.stack([torch.from_numpy(data[i + 1: i + block_size + 1].astype(np.int64)) for i in indices])
    if device is not None:
        xs, ys = xs.to(device), ys.to(device)
    return xs, ys

if __name__ == "__main__":
    download_tinystories()