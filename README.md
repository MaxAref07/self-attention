# MiniGPT to Llama from Scratch

Decoder-only language model implemented from scratch in PyTorch (~720 lines of core code), evolved step by step from a GPT-2 baseline to a Llama-style architecture (RMSNorm, RoPE, SwiGLU, GQA, KV-Cache) and evaluated under a fixed 81.9M token budget on TinyStories (Apple M4 MPS).

Compared to the initial GPT-2 baseline, the final Llama model cuts parameter count by 23.5% (6.91M -> 5.28M), shrinks KV-Cache memory by 4x, reduces validation perplexity by 24.5% (11.90 -> 8.98), extrapolates to 2x unseen context length without fine-tuning, and reaches the baseline's final 5,000-step validation loss at step 2,000 (40% of the compute budget).

## Results (TinyStories, 5,000 Steps / 81.9M Tokens)

All three full runs share the same dataset (100k train stories / 23.0M tokens, 5k val stories / 1.05M tokens, 4096-vocab byte-level BPE), `block_size=256`, `batch_size=64` (16,384 tok/step), `lr=3e-4 -> 3e-5` (cosine), `max_grad_norm=1.0`, `seed=42`, Apple M4 MPS.

| Stage | Architecture & Training Setup | Params | Best Val Loss | Best Val PPL | Step to Match Stage 1 | KV-Cache |
|---|---|---:|---:|---:|---:|---|
| Stage 1 | GPT-2 baseline (LayerNorm, learned pos_emb, GELU, MHA, fp32) | 6,905,856 | 2.4764 | 11.90 | 4,999 (100%) | none |
| Stage 2 | + Weight tying, matched init, LR warmup, grad accum, bf16 | 5,853,184 (-15.2%) | 2.2446 | 9.44 (-20.7%) | 2,400 (48%) | none |
| Stage 3 | Llama (RMSNorm, RoPE, SwiGLU ff=704, GQA 8Q/2KV, bf16) | **5,282,816 (-23.5%)** | **2.1951** | **8.98 (-24.5%)** | **2,000 (40%)** | **4x smaller (2 KV heads)** |

![Stage 1 vs Stage 2 vs Stage 3 validation curves](assets/stage_comparison.png)

## Stage 3 Ablations & Inference Benchmarks

Each Llama component was added one at a time and evaluated on a fixed 1,001-step budget (~16.4M tokens, `bf16`, `seed=42`) before running the final 5,000-step training.

| Step | Change | Params | Val Loss @ 1000 | Val PPL @ 1000 | Throughput (MPS) | Notes |
|---|---|---:|---:|---:|---:|---|
| 3.1 | LayerNorm -> RMSNorm | 5,849,856 | 3.2995 | 27.10 | ~62.5k tok/s | 0.0 max diff vs `F.rms_norm` |
| 3.2 | Learned pos_emb -> RoPE | 5,784,320 | 3.0904 | 21.99 | ~55.0k tok/s | -18.9% ppl, removes pos_emb table |
| 3.3 | GELU MLP (1024) -> SwiGLU (704) | 5,874,944 | 3.0631 | 21.39 | ~42.0k tok/s | Parameter parity with GELU 4d |
| 3.4 | MHA (8 KV) -> GQA (2 KV) | 5,282,816 | 3.1116 | 22.46 | ~53.3k tok/s | -10.1% params, 4x smaller KV-Cache, +27% faster |

![Stage 3 ablations and KV-Cache CPU throughput](assets/stage3_benchmarks.png)

### RoPE Context-Length Extrapolation

Evaluated the Step 3.2 checkpoint trained strictly at `T=256` on longer unseen contexts with zero fine-tuning (learned positional embeddings fail past `T=256`):

| Eval Context Length | Overall Val Loss (PPL) | Unseen Tail `[256:T]` Val Loss (PPL) |
|---:|---:|---:|
| 256 (train length) | 3.0872 (21.92) | - |
| 384 (1.5x) | 3.0773 (21.70) | 3.0740 (21.63) |
| 512 (2.0x) | 3.1095 (22.41) | 3.1204 (22.66) |

### KV-Cache Equivalence & Throughput

Verified greedy decoding (`temperature=0`, 100 tokens) against full uncached recomputation: exact token match on both CPU (`max_logit_diff = 6.68e-6`) and MPS (`max_logit_diff = 7.63e-6`). Cache is stored after RoPE and before `repeat_interleave`, preserving the 4x GQA memory reduction `(B, 2, T, 32)` per layer.

On Apple M4 CPU (`batch_size=1`, 5.28M Llama), KV-Cache speeds up generation by **2.88x** at 100 tokens (336 -> 965 tok/s), **4.43x** at 200 tokens (190 -> 840 tok/s), and **5.40x** at 400 tokens (134 -> 722 tok/s).

## Sample Generations

Unedited outputs from the 5.28M Stage 3 Llama checkpoint (`checkpoints/best_model.pt`) running on Apple M4 CPU with KV-Cache enabled (`top_k=20`, stopping on `<|endoftext|>`):

```text
Prompt: "One sunny day, Lily found a" (temp=0.75, 138 tokens, 820 tok/s)

One sunny day, Lily found a big, red ball and started to kick it. She was having
so much fun playing with it all day.

Lily's mom asked her to help her put the ball in the ball. She put the ball on
the ground and then put it in Lily's pocket. But when she was done, she
accidentally hurt her knee and it hurt her. The ball broke into pieces and Lily
was hurt.

Lily was sad and didn't know what to do. She realized that it was important to
keep her toys safe so it wouldn't go near it. From that day on, Lily and her
mom became the best of friends and always made sure to keep her clothes safe.
```

```text
Prompt: "One day, Mia went to the park" (temp=0.70, 142 tokens, 823 tok/s)

One day, Mia went to the park with her mom and saw a big slide. She wanted to
climb the slide and climb on it.

Mia ran to the slide and climbed it. She ran to the slide and climbed it. She
was very happy. She jumped and jumped and jumped on the slide. She laughed and
said, "Look, Mia! I can ride on the slide!"

Mia smiled and said, "I love you, Sara. You are very silly!"

Mia smiled and laughed. She said, "Thank you, Mia. You are a great friend." She
laughed and said, "You're welcome, Mia. I'm glad you were safe. You are a good
friend."
```

## Engineering Notes

A few concrete findings recorded during development (full experiment logs, debugging traces, and tokenizer benchmarks are in [EXPERIMENTS.md](EXPERIMENTS.md)):

- **Embedding init scale mismatch:** When enabling weight tying in Stage 2, initializing `token_emb` to `N(0, 0.02)` while leaving `pos_emb` at PyTorch's default `std=1.0` made positional variance 2,500x larger than token variance. Validation loss flatlined at 6.00 (unigram entropy). Matching `pos_emb` to `N(0, 0.02)` immediately dropped step-400 loss to 3.64.
- **fp16 underflow vs bf16 stability:** On M4 MPS without `GradScaler`, `fp16` degraded 100-step validation perplexity from 284.1 to 740.5 due to gradient underflow in 5-bit exponent precision. `bf16` matched `fp32` loss within 0.0001 with no scaler overhead and ~4% higher throughput.
- **Unfused Python ops vs fused kernels:** Although `RMSNorm` does less arithmetic than `LayerNorm`, our eager Python `RMSNorm` ran ~12% slower than PyTorch's fused `nn.LayerNorm` (62.5k vs 71.2k tok/s) at `d=256` because Metal kernel-launch overhead across 13 norm layers outweighs the saved FLOPs.
- **CPU vs MPS at batch=1 decode:** For a 5.28M model at `batch_size=1`, eager MPS is launch-bound (~4ms/step regardless of `T=1` or `T=256`), making CPU with KV-Cache ~3x faster for single-sequence inference (~820 to 965 tok/s), while MPS still dominates batched training (`batch_size=64`) by >10x.

## Repository Structure

```text
self-attention/
├── model.py              # ~207 lines: RMSNorm, RoPE, SwiGLU, GQA, KV-Cache, MiniGPT
├── train.py              # ~196 lines: bf16 AMP, LR warmup + cosine decay, grad accum, CSV logging
├── generate.py           # ~92 lines: KV-Cache inference, top-k / greedy decoding, tok/s timing
├── dataset.py            # ~61 lines: TinyStories download, uint16 .bin + np.memmap batching
├── tokenizer.py          # ~84 lines: BaseTokenizer, ScratchBPETokenizer, FastTokenizer (~97x faster)
├── bpe_scratch.py        # ~80 lines: educational byte-level BPE implemented from scratch
├── tests/
│   ├── test_model.py     # GQA/MHA/MQA shapes, causal no-leak, KV-Cache, RMSNorm, RoPE, weight tying
│   └── test_tokenizer.py # round-trip and save/load tests for both tokenizers
├── assets/               # training curves and benchmark charts
└── EXPERIMENTS.md        # detailed run logs, sanity checks, and ablation metrics
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Download TinyStories subset (100k train / 5k val) into data/
python dataset.py

# 2. Train the 5.28M Llama model (5,000 steps, bf16, GQA 8Q/2KV, SwiGLU ff=704)
python train.py

# 3. Generate text with KV-Cache (pass --no-cache to benchmark uncached decode)
python generate.py --prompt "Once upon a time, a little dog" --device cpu --max-new-tokens 150 --temperature 0.75 --top-k 20

# 4. Run the CPU unit test suite (14 tests, < 1s)
pytest -v
```
