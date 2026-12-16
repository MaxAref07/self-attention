# MiniGPT from Scratch

Minimal decoder-only Transformer (GPT-style) language model implemented from scratch in PyTorch, paired with a custom byte-level BPE tokenizer.

## Project Structure

```text
self-attention/
├── model.py          # scaled_dot_product_attention, causal_mask, MultiHeadAttention, TransformerBlock, MiniGPT
├── bpe_scratch.py    # Custom byte-level BPE tokenizer (train, encode, decode, save/load)
├── dataset.py        # Text loading, token caching, train/val split, batch sampling
├── train.py          # Training loop, periodic train/val evaluation, best checkpoint saving
├── generate.py       # Text generation from a saved checkpoint and tokenizer
├── requirements.txt  # Python dependencies
├── data/             # (gitignored) Raw text datasets (e.g., input.txt) and cached token tensors
└── checkpoints/      # (gitignored) Saved model weights, optimizer state, and BPE tokenizer
```

## Setup

```bash
pip install -r requirements.txt
```

Place your training corpus at `data/input.txt` (for example, Tiny Shakespeare).

## Usage

### Train

```bash
python3 train.py
```

Common options:

```bash
python3 train.py \
  --data-path data/input.txt \
  --vocab-size 512 \
  --block-size 256 \
  --batch-size 64 \
  --max-steps 5000 \
  --eval-interval 200
```

Artifacts are saved to `checkpoints/` (`bpe_tokenizer.pkl`, `best_model.pt`, `optimizer.pt`), and encoded tokens are cached in `data/`.

### Generate

```bash
python3 generate.py --prompt "ROMEO:\n" --max-new-tokens 200 --temperature 0.8 --top-k 10
```
