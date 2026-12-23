import argparse
import csv
import math
import os
import random
import time
import numpy as np
import torch
import torch.nn.functional as F

from dataset import get_batch, load_or_encode_tokens
from model import MiniGPT
from tokenizer import FastTokenizer
from contextlib import nullcontext

def get_device(requested=None):
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size, device, eval_iters=20, ctx=nullcontext()):
    model.eval()
    train_loss_sum = 0.0
    val_loss_sum = 0.0

    for _ in range(eval_iters):
        xb, yb = get_batch(train_data, batch_size, block_size, device=device)
        xb_val, yb_val = get_batch(val_data, batch_size, block_size, device=device)
        with ctx:
            logits_train = model(xb)
            train_loss_sum += F.cross_entropy(
                logits_train.reshape(-1, logits_train.size(-1)), yb.reshape(-1)
            ).item()
            logits_val = model(xb_val)
            val_loss_sum += F.cross_entropy(
                logits_val.reshape(-1, logits_val.size(-1)), yb_val.reshape(-1)
            ).item()

    model.train()
    return train_loss_sum / eval_iters, val_loss_sum / eval_iters

def parse_args():
    parser = argparse.ArgumentParser(description="Train MiniGPT with scratch BPE tokenizer.")
    parser.add_argument("--amp-dtype", type=str, default="bf16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--num-kv-heads", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--train-path", type=str, default="data/tinystories_train_100k.txt")
    parser.add_argument("--val-path", type=str, default="data/tinystories_val_5k.txt")
    parser.add_argument("--checkpoints-dir", type=str, default="checkpoints")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ff-dim", type=int, default=1024)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()

def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    if step < warmup_steps:
        lr = max_lr * (step + 1) / warmup_steps
        return lr
    if step >= max_steps:
        return min_lr

    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    coef = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coef * (max_lr - min_lr)

def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = get_device(args.device)
    type_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    effective_dtype = "fp32" if device == "cpu" else args.amp_dtype
    if effective_dtype == "fp32":
        ctx = nullcontext()
    else:
        ctx = torch.amp.autocast(device_type=device, dtype=type_map[effective_dtype])
    print(f"Using device: {device} | amp_dtype: {effective_dtype}")

    os.makedirs(args.checkpoints_dir, exist_ok=True)
    weights_path = os.path.join(args.checkpoints_dir, "best_model.pt")
    optimizer_path = os.path.join(args.checkpoints_dir, "optimizer.pt")
    tok_path = os.path.join(args.checkpoints_dir, f"fast_bpe_{args.vocab_size}.json")

    if os.path.exists(tok_path):
        tok = FastTokenizer.load(tok_path)
    else:
        tok = FastTokenizer(vocab_size=args.vocab_size)
        tok.train([args.train_path])
        tok.save(tok_path)

    train_data = load_or_encode_tokens(args.train_path, tok, cache_path=f"data/train_v{tok.vocab_size}.bin")
    val_data = load_or_encode_tokens(args.val_path, tok, cache_path=f"data/val_v{tok.vocab_size}.bin")

    model_config = {
        "num_kv_heads": args.num_kv_heads,
        "vocab_size": tok.vocab_size,
        "max_seq_len": args.block_size,
        "embed_dim": args.embed_dim,
        "num_heads": args.num_heads,
        "ff_dim": args.ff_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
    }
    model = MiniGPT(**model_config).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print("Number of parameters: ", num_params)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")

    last_eval_time = time.perf_counter()
    tokens_since_eval = 0

    metrics_path = os.path.join(args.checkpoints_dir, "metrics.csv")
    with open(metrics_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "train_loss", "val_loss", "val_ppl", "tokens_per_sec", "lr"])

    for step in range(args.max_steps):
        optimizer.zero_grad()

        for accum_step in range(args.grad_accum_steps):
            tokens_since_eval += args.batch_size * args.block_size
            xb, yb = get_batch(train_data, args.batch_size, args.block_size, device=device)
            with ctx:
                logits = model(xb)
                loss_partial = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1)) / args.grad_accum_steps
            loss_partial.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.step()

        if step % args.eval_interval == 0 or step == args.max_steps - 1:
            dt = time.perf_counter() - last_eval_time
            tokens_per_sec = tokens_since_eval / dt
            train_loss, val_loss = estimate_loss(
                model=model,
                train_data=train_data,
                val_data=val_data,
                batch_size=args.batch_size,
                block_size=args.block_size,
                device=device,
                eval_iters=args.eval_iters,
                ctx=ctx,
            )
            val_ppl = math.exp(val_loss)

            tokens_since_eval = 0
            last_eval_time = time.perf_counter()

            with open(metrics_path, "a", newline="") as f:
                csv.writer(f).writerow(
                    [step, f"{train_loss:.4f}", f"{val_loss:.4f}", f"{val_ppl:.2f}", f"{tokens_per_sec:.0f}", f"{lr:.6e}"])

            print(f"step {step:5d} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f} | val ppl: {val_ppl:.4f} | tok/s: {tokens_per_sec:.0f} | lr: {lr:.2e}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": model_config,
                        "step": step,
                        "val_loss": val_loss,
                    },
                    weights_path,
                )
                torch.save(optimizer.state_dict(), optimizer_path)

    print(f"Training complete. Best val loss: {best_val_loss:.4f} (saved to {weights_path})")

if __name__ == "__main__":
    train(parse_args())