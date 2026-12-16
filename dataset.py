import os
import torch

from bpe_scratch import encode_bpe


def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_or_encode_tokens(text_path, merges, cache_path=None):
    if cache_path and os.path.exists(cache_path):
        tokens = torch.load(cache_path, weights_only=True)
        print(f"Encoded tokens loaded from cache: {cache_path} ({len(tokens):,} tokens)")
        return tokens

    text = load_text(text_path)
    tokens = torch.tensor(encode_bpe(text, merges), dtype=torch.long)

    if cache_path:
        parent = os.path.dirname(cache_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(tokens, cache_path)
        print(f"Encoded {len(tokens):,} tokens and cached to {cache_path}")

    return tokens


def train_val_split(tokens, train_ratio=0.9):
    split_idx = int(train_ratio * len(tokens))
    return tokens[:split_idx], tokens[split_idx:]


def get_batch(data, batch_size, block_size, device=None):
    indices = torch.randint(len(data) - block_size, (batch_size,))
    xs = torch.stack([data[i : i + block_size] for i in indices])
    ys = torch.stack([data[i + 1 : i + block_size + 1] for i in indices])
    if device is not None:
        xs, ys = xs.to(device), ys.to(device)
    return xs, ys
