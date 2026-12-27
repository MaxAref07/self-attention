import argparse
import time
import torch

from tokenizer import FastTokenizer
from model import MiniGPT

def get_device(requested=None):
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def load_model(checkpoint_path, vocab_size, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        config = checkpoint["config"]
        state_dict = checkpoint["model_state_dict"]
    else:
        config = {
            "vocab_size": vocab_size,
            "max_seq_len": 256,
            "embed_dim": 256,
            "num_heads": 8,
            "ff_dim": 1024,
            "num_layers": 6,
        }
        state_dict = checkpoint

    model = MiniGPT(**config).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model

def parse_args():
    parser = argparse.ArgumentParser(description="Generate text from a trained MiniGPT checkpoint.")
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/fast_bpe_4096.json")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--no-cache", action="store_true", help="Disable KV-cache during generation.")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-heads", type=int, default=8)
    return parser.parse_args()

def main():
    args = parse_args()
    device = get_device(args.device)

    tok = FastTokenizer.load(args.tokenizer)
    model = load_model(args.checkpoint, vocab_size=tok.vocab_size, device=device)

    prompt_ids = tok.encode(args.prompt)
    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    eos_ids = tok.encode("<|endoftext|>")
    eos_token_id = eos_ids[0] if len(eos_ids) == 1 else None

    use_cache = not args.no_cache
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    out = model.generate(
        context,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=eos_token_id,
        use_cache=use_cache,
    )
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    num_new_tokens = out.shape[1] - context.shape[1]
    tok_per_sec = num_new_tokens / elapsed if elapsed > 0 else 0.0

    print(tok.decode(out[0].tolist()))
    print(f"\n[Generated {num_new_tokens} tokens in {elapsed:.3f}s ({tok_per_sec:.1f} tok/s) | kv_cache={use_cache}]")

if __name__ == "__main__":
    main()