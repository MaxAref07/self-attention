import argparse
import torch

from bpe_scratch import decode_bpe, encode_bpe, load_bpe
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
    parser.add_argument("--prompt", type=str, default="ROMEO:\n")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/bpe_tokenizer.pkl")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device(args.device)

    merges, vocab = load_bpe(args.tokenizer)
    model = load_model(args.checkpoint, vocab_size=len(vocab), device=device)

    prompt_ids = encode_bpe(args.prompt, merges)
    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    out = model.generate(
        context,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(decode_bpe(out[0].tolist(), vocab))


if __name__ == "__main__":
    main()
