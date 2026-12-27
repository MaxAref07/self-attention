# Experiment Log & Engineering Notes

Running log of training runs, benchmarks, sanity checks, and debugging cases for `self-attention` (MiniGPT -> Llama).

---

## Stage 1 — TinyStories & Fast Tokenizer Baseline

### Tokenizer Benchmark (50k chars of TinyStories val)
| Tokenizer | Vocab Size | Compression | Time | Speedup |
|---|---:|---:|---:|---:|
| `ScratchBPETokenizer` | 512 | 2.50 chars/tok | 0.9430s | 1x |
| `FastTokenizer` (HF `tokenizers`) | 4096 | 3.95 chars/tok | 0.0097s | ~97x |

### Official GPT-2 Baseline (`main` @ `50af7ff`)
- **Dataset:** TinyStories 100k train (23,040,586 tokens) / 5k val (1,053,311 tokens), `FastTokenizer` (`vocab=4096`), `uint16` `.bin` + `np.memmap`.
- **Model:** `MiniGPT` — 6 layers, 8 heads, `embed_dim=256`, `ff_dim=1024`, `block_size=256`, `dropout=0.2`, untied `token_emb` / `lm_head` (`bias=True`).
- **Parameters:** `6,905,856`
- **Training:** 5000 steps, `batch_size=64` (16,384 tok/step, ~81.9M tokens total), `AdamW`, `CosineAnnealingLR` (`lr=3e-4 -> 3e-5`), `max_grad_norm=1.0`, `seed=42`, Apple MPS.
- **Checkpoints:** `checkpoints/best_model.pt`, `checkpoints/metrics.csv`.
- **Key checkpoints:**
  - Step 0: `train_loss=8.2507`, `val_loss=8.2566`, `val_ppl=3853.12`
  - Step 200: `train_loss=4.1822`, `val_loss=4.1794`, `val_ppl=65.33`, `67,836 tok/s`
  - Step 400: `train_loss=3.6900`, `val_loss=3.7180`, `val_ppl=41.18`, `67,400 tok/s`
  - Step 1000: `train_loss=3.1183`, `val_loss=3.1348`, `val_ppl=22.98`, `66,346 tok/s`
  - Step 2000: `train_loss=2.7242`, `val_loss=2.7479`, `val_ppl=15.61`, `67,480 tok/s`
  - Step 3000: `train_loss=2.5513`, `val_loss=2.5810`, `val_ppl=13.21`, `66,301 tok/s`
  - Step 4000: `train_loss=2.4667`, `val_loss=2.5072`, `val_ppl=12.27`, `67,010 tok/s`
  - Step 4999 (best): `train_loss=2.4466`, **`val_loss=2.4764`**, **`val_ppl=11.90`**, `~67,000 tok/s`

---

## Stage 2 — Modern LLM Training Engineering

### 2.1 Weight Tying (`token_emb` <-> `lm_head`)
- **Change (`model.py`):** `lm_head = nn.Linear(embed_dim, vocab_size, bias=False)`, tied `self.token_emb.weight = self.lm_head.weight`, initialized `token_emb.weight` and `pos_emb.weight` with `N(0, 0.02)`.
- **Parameters:** `5,853,184` (`-1,052,672` / **-15.2%** vs baseline).
- **Sanity check:** `token_emb.weight is lm_head.weight == True`, `grad` shared, `lm_head.bias is None`, `weight std = 0.02`, initial loss `8.4248` (theoretical `ln(4096) = 8.3178`).

#### 400-Step Comparison vs Baseline
| Step | Baseline (6.91M) `val_loss` | WT (no `pos_emb` init) | WT + `pos_emb` init (5.85M) | Delta vs Baseline |
|---:|---:|---:|---:|---:|
| 0 | 8.2566 (`ppl 3853.12`) | 8.2054 (`ppl 3660.49`) | **8.0200** (`ppl 3041.24`) | -0.2366 |
| 200 | 4.1794 (`ppl 65.33`) | 6.0057 (`ppl 405.74`) | **4.1544** (`ppl 63.72`) | **-0.0250** (`-1.61 ppl`) |
| 400 | 3.7180 (`ppl 41.18`) | 6.0033 (`ppl 404.75`) | **3.6434** (`ppl 38.22`) | **-0.0746** (`-2.96 ppl`) |

- **Notes on run setup:** Second WT run used `--max-steps 401 --min-lr 3e-4` so LR stayed flat at `3e-4`, matching the first 400 steps of the 5000-step baseline (where cosine decay is still at `~2.96e-4`). Throughput: `~66,100 tok/s`.

#### Debugging Case: Embedding Init Mismatch (Unigram Plateau at `6.00`)
- **Symptom:** After enabling weight tying and initializing `token_emb.weight` with `N(0, 0.02)`, `val_loss` dropped to `6.0057` at step 200 and completely flatlined at `6.0033` at step 400 (vs `4.18 -> 3.72` baseline).
- **Root cause:** `x = self.token_emb(idx) + self.pos_emb(positions)`. While `token_emb` was re-initialized to `std = 0.02`, `pos_emb` remained at PyTorch's default `nn.Embedding` init of `std = 1.0`. That made `pos_emb` **50x larger in amplitude** (`2,500x` larger in variance: `1.0` vs `0.0004`), so **99.96%** of the input signal variance was positional noise and only **0.04%** was the actual token. The model could not read the words and got stuck predicting unigram token frequencies (`~6.0` nats).
- **Fix:** Added `nn.init.normal_(self.pos_emb.weight, mean=0, std=0.02)` so both embeddings start at the same scale (matching GPT-2).
- **Result:** Plateau vanished immediately; `val_loss` at step 400 jumped from `6.0033` to `3.6434` (`-0.0746` better than the larger untied baseline).

### 2.2 LR Warmup + Cosine Decay
- **Change (`train.py`):** Replaced `CosineAnnealingLR` with a pure `get_lr(step, warmup_steps, max_steps, max_lr, min_lr)` function (linear warmup over `[0, warmup_steps)`, cosine decay over `[warmup_steps, max_steps)`, clamped to `min_lr` for `step >= max_steps`). Added `--warmup-steps` (default `200`), updated `optimizer.param_groups` before `optimizer.step()`, and logged `lr` to stdout and `metrics.csv`.
- **Sanity check:**
  - `warmup=200, max=5000, 3e-4 -> 3e-5`: `step 0 = 1.50e-06`, `step 99 = 1.50e-04`, `step 199 = 3.00e-04`, `step 200 = 3.00e-04`, `step 2600 = 1.65e-04`, `step 4999 = 3.00e-05`, `step 6000 = 3.00e-05`.
  - Edge cases `warmup=0` and `max_steps < warmup_steps` passed with no division by zero.
  - 5-step MPS smoke test (`--max-steps 5 --warmup-steps 3`) verified `lr` column in `metrics.csv` (`1.00e-04 -> 3.00e-04 -> 1.65e-04`).

### 2.3 Gradient Accumulation
- **Change (`train.py`):** Added `--grad-accum-steps` (default `1`). Moved `optimizer.zero_grad()` before the inner accumulation loop, moved `tokens_since_eval += args.batch_size * args.block_size` inside the loop, and called `(loss_partial / args.grad_accum_steps).backward()` per micro-batch so activation graphs are freed immediately while gradients accumulate in `param.grad`. `clip_grad_norm_`, `get_lr`, and `optimizer.step()` run once per optimizer step.
- **Sanity check:**
  - Exact equivalence test (`dropout=0.0`, `batch=8, accum=1` vs `batch=2, accum=4`): **`max grad diff = 1.77e-08`** (float32 rounding noise).
  - 4-step MPS smoke test (`--batch-size 4 --grad-accum-steps 4 --max-steps 4 --warmup-steps 2`) passed cleanly; `val_loss` dropped `8.1003 -> 7.8449` and `tok/s` reflected the 4x token count (`5,769` vs `2,415` at step 2 with `accum=1`).

### 2.4 Mixed Precision (`torch.amp.autocast`)
- **Change (`train.py`):** Added `--amp-dtype` (`choices=["fp32", "bf16", "fp16"]`, default `"bf16"`, auto-fallback to `"fp32"` on CPU). Built reusable `ctx = nullcontext()` for `fp32` / `cpu` and `torch.amp.autocast(device_type=device, dtype=...)` otherwise; wrapped forward + loss in both training micro-loop and `estimate_loss()`, keeping `.backward()` outside `autocast`.

#### Apple M4 MPS Benchmark (`101` steps, `batch_size=64`, `block_size=256`, `warmup_steps=20`, `5.85M` params)
| `--amp-dtype` | `val_loss` @ 50 | `val_loss` @ 100 | `val_ppl` @ 100 | Throughput (`tok/s`) | Notes |
|---|---:|---:|---:|---:|---|
| `fp32` | 5.9429 | 5.6494 | 284.13 | ~68,240 | Reference |
| **`bf16`** | **5.9429** | **5.6495** | **284.14** | **~71,180** (peak `71,485`) | **Matches `fp32` to 4 decimals, +4.3% faster, no `GradScaler` needed** |
| `fp16` | 6.9803 | 6.6073 | 740.48 | ~71,535 (peak `71,951`) | **Degraded (+0.96 loss) without `GradScaler` due to gradient underflow** |

#### Engineering Observation: `fp16` Underflow vs `bf16` Stability
- Even on a small 5.85M model, running `fp16` without `GradScaler` caused immediate convergence degradation (`val_ppl 740.5` vs `284.1` at step 100) because small gradients (`< 6e-5`) underflow to zero in 5-bit exponent `fp16`.
- `bf16` (8-bit exponent, same dynamic range as `fp32`) matched `fp32` loss to `0.0001` with zero scaling overhead and ~4–5% speedup on M4 MPS (modest speedup because a 5.85M / `d=256` model is kernel-launch overhead bound rather than matmul compute bound; larger models benefit much more).

### Official Stage 2 Full Run (5,000 steps, `bf16`, Apple M4 MPS)
- **Dataset:** TinyStories 100k train (`23,040,586` tokens) / 5k val (`1,053,311` tokens), `FastTokenizer` (`vocab=4096`).
- **Model:** `MiniGPT` (6 layers, 8 heads, `embed_dim=256`, `ff_dim=1024`, `block_size=256`, `dropout=0.2`), tied `token_emb` <-> `lm_head` (`bias=False`), `N(0, 0.02)` init for `token_emb` and `pos_emb` — **`5,853,184` params** (`-15.2%` vs Stage 1).
- **Training:** 5,000 steps (`~81.9M` tokens), `batch_size=64`, `grad_accum_steps=1`, `warmup_steps=200`, `lr=3e-4 -> 3e-5` (cosine), `amp_dtype=bf16`, `max_grad_norm=1.0`, `seed=42`, Apple M4 MPS (duration: `20m45s`).
- **Checkpoints:** `checkpoints/best_model.pt`, `checkpoints/metrics.csv` (Stage 1 baseline archived in `checkpoints/stage1_baseline/`).

#### Stage 1 vs Stage 2 Comparison (same 5,000-step / 81.9M-token budget)
| Metric | Stage 1 Baseline (`fp32`, untied) | Stage 2 (`bf16`, WT + Warmup) | Delta |
|---|---:|---:|---:|
| Parameters | 6,905,856 | **5,853,184** | **-15.2%** (`-1.05M`) |
| Step 1000 `val_loss` (`ppl`) | 3.1348 (`22.98`) | **3.0011** (`20.11`) | -0.1337 |
| Step 2000 `val_loss` (`ppl`) | 2.7479 (`15.61`) | **2.5823** (`13.23`) | -0.1656 |
| Step 2400 `val_loss` (`ppl`) | 2.6736 (`14.49`) | **2.4773** (`11.91`) | Matches Stage 1 5000-step final at **48% of budget!** |
| Step 3000 `val_loss` (`ppl`) | 2.5810 (`13.21`) | **2.3620** (`10.61`) | -0.2190 |
| Step 4000 `val_loss` (`ppl`) | 2.5072 (`12.27`) | **2.2818** (`9.79`) | -0.2254 |
| Final `train_loss` (step 4999) | 2.4466 | **2.2107** | -0.2359 |
| **Best `val_loss`** | 2.4764 | **2.2446** | **-0.2318** |
| **Best `val_ppl`** | 11.90 | **9.44** | **-2.46 (-20.7%)** |
| Throughput (`tok/s`) | ~67,000 | **~71,200** | **+6.3%** |

- **Key Takeaway:** Weight tying + matched `N(0, 0.02)` embedding init + LR warmup + `bf16` cut parameter count by **15.2%**, sped up training by **+6.3%**, reached Stage 1's final validation loss in **less than half the training steps** (step 2400 vs 4999), and reduced final validation perplexity by **20.7%** (`11.90 -> 9.44`).
- **Generation sanity check:** Verified `generate.py` loads the tied `bias=False` checkpoint cleanly and produces coherent TinyStories continuations.

---

## Stage 3 — GPT -> Llama Evolution via Ablations

All intermediate Stage 3 ablations share a fixed **1,001-step** budget (`~16.4M` tokens, `batch_size=64`, `block_size=256`, `warmup_steps=200`, `lr=3e-4 -> 3e-5` cosine, `amp_dtype=bf16`, `seed=42`, Apple M4 MPS), followed by a full 5,000-step final Llama run vs Stage 2.

### 3.1 `LayerNorm` -> `RMSNorm`
- **Change (`model.py`):** Implemented `RMSNorm(nn.Module)` from scratch (`fp32` upcast for `mean(x^2)` + `torch.rsqrt(mean_sq + eps)` -> `.type_as(x) * weight`, `eps=1e-6`, no centering / no `bias`). Replaced `nn.LayerNorm` in `TransformerBlock` (`norm1`, `norm2`) and `MiniGPT` (`ln_f`).
- **Parameters:** `5,849,856` (`-3,328` vs Stage 2 `5,853,184`, removing `13 * 256` bias weights).
- **Sanity check:** Bit-exact match against PyTorch `F.rms_norm` in `fp32` (`max diff = 0.0` for forward, `dx`, and `dw`) and `bf16` (`max diff = 0.0`); finite outputs/grads on zero vectors; MPS `bf16` autocast pass clean.
- **1,001-Step Ablation Run (`checkpoints/stage3_rmsnorm/`, `4m57s`):**
  - Step 0: `train_loss=8.3745`, `val_loss=8.3688`, `val_ppl=4310.52`, `lr=1.50e-06`
  - Step 200 (exact same LR `3.00e-04` as Stage 2): `train_loss=4.5112`, `val_loss=4.5293`, `val_ppl=92.69` (vs Stage 2 `val_loss=4.5193`, `val_ppl=91.77`)
  - Step 400: `train_loss=3.7882`, `val_loss=3.8106`, `val_ppl=45.18`, `lr=2.61e-04`
  - Step 600: `train_loss=3.4982`, `val_loss=3.5123`, `val_ppl=33.52`, `lr=1.65e-04`
  - Step 800: `train_loss=3.3457`, `val_loss=3.3784`, `val_ppl=29.33`, `lr=6.98e-05`
  - Step 1000 (best): `train_loss=3.2647`, **`val_loss=3.2995`**, **`val_ppl=27.10`**, `~62,500 tok/s`
- **Engineering Observation (Unfused Python vs Fused C++/MPS Kernel):** Although `RMSNorm` performs less math than `LayerNorm`, our pure-Python implementation ran at `~62,500 tok/s` vs `~71,200 tok/s` (`-12%`) for PyTorch's fused `nn.LayerNorm` on M4 MPS. On a small `d=256` model, launching ~7 separate eager MPS ops per norm across 13 norm layers adds noticeable kernel-launch overhead compared to a single fused kernel — a clear practical demonstration of why production LLMs rely on fused kernels (`F.rms_norm`, Triton, or `torch.compile`).

### 3.2 Learned Positional Embeddings -> `RoPE`
- **Change (`model.py`):** Removed `self.pos_emb` (`nn.Embedding(max_seq_len, embed_dim)`). Implemented real-valued `compute_rope_cos_sin` (`fp32`, `base=10000.0`), `rotate_half`, and `apply_rope` (preserving input dtype via `.type_as(x)`). Applied `RoPE` to `Q` and `K` only (leaving `V` untouched) inside `MultiHeadAttention.forward`.
- **Parameters:** `5,784,320` (`-65,536` vs Step 3.1 `5,849,856`).
- **Sanity check:**
  - Relative-position invariance `dot(RoPE(q, 7), RoPE(k, 2))` vs `dot(RoPE(q, 107), RoPE(k, 102))`: `diff = 1.91e-06`.
  - Norm preservation `||RoPE(x)|| == ||x||`: `diff = 0.00e+00`.
  - Pure `bf16` (no autocast) and MPS `bf16` autocast forward/backward passed at `T = 64, 256, 512`.
- **1,001-Step Ablation Run (`checkpoints/stage3_rope/`, `5m30s`) vs Step 3.1 (`RMSNorm + pos_emb`):**
  | Step | `RMSNorm + pos_emb` (`5.85M`) | `RMSNorm + RoPE` (`5.78M`) | Delta |
  |---:|---:|---:|---:|
  | 200 | `4.5293` (`ppl 92.69`) | **`4.4472`** (`ppl 85.39`) | `-0.0821` |
  | 400 | `3.8106` (`ppl 45.18`) | **`3.5187`** (`ppl 33.74`) | `-0.2919` |
  | 600 | `3.5123` (`ppl 33.52`) | **`3.2453`** (`ppl 25.67`) | `-0.2670` |
  | 800 | `3.3784` (`ppl 29.33`) | **`3.1079`** (`ppl 22.37`) | `-0.2705` |
  | **1000 (best)** | `3.2995` (`ppl 27.10`) | **`3.0904`** (**`ppl 21.99`**) | **`-0.2091` (`-18.9%` ppl!)** |
  - Throughput: `~55,000 tok/s` (vs `~62,500 tok/s` in Step 3.1 due to eager Python `rotate_half` / `apply_rope` ops across 6 layers).
- **Context-Length Extrapolation Test (model trained strictly at `T = 256`):**
  | Eval Context `T` | Overall `val_loss` (`ppl`) | Extrapolated Tail `[256:T]` `val_loss` (`ppl`) | Notes |
  |---:|---:|---:|---|
  | 128 | `3.1422` (`23.16`) | — | Shorter context |
  | **256** | **`3.0872` (`21.92`)** | — | Training length |
  | **384 (1.5x)** | **`3.0773` (`21.70`)** | **`3.0740` (`21.63`)** | Better than `T=256` with zero fine-tuning! |
  | **512 (2.0x)** | **`3.1095` (`22.41`)** | **`3.1204` (`22.66`)** | Only `+0.022` loss at 2x unseen length (learned `pos_emb` crashes at `T=257`) |

### 3.3 `MLP (GELU)` -> `SwiGLU`
- **Change (`model.py`):** Implemented `SwiGLU(nn.Module)` (`w_down(SiLU(w_gate(x)) * w_up(x))`, `bias=False` on all 3 projections) and replaced `nn.Sequential(Linear, GELU, Linear)` in `TransformerBlock`. Adjusted `--ff-dim` from `1024` (`4d`) to `704` (`(2/3) * 1024 = 682.67` rounded to multiple of `64`) for fair parameter parity (`3 * d * h ≈ 2 * d * 4d`).
- **Parameters:** `5,874,944` (`+90,624` / `+1.57%` vs Step 3.2 `5,784,320`, virtually identical to Stage 2's `5,853,184`).
- **Sanity check:** Verified shapes `(B, T, 256)`, `540,672` params/block, finite non-zero gradients on `w_gate`/`w_up`/`w_down`, and clean MPS `bf16` autocast pass.
- **1,001-Step Ablation Run (`checkpoints/stage3_swiglu/`, `--ff-dim 704`, `7m15s`) vs Step 3.2 (`RoPE + GELU`):**
  | Step | `RoPE + GELU` (`ff=1024`, `5.78M`) | `RoPE + SwiGLU` (`ff=704`, `5.87M`) | Delta |
  |---:|---:|---:|---:|
  | 200 | `4.4472` (`ppl 85.39`) | `4.6901` (`ppl 108.87`) | `+0.2429` (slower early warmup) |
  | 400 | `3.5187` (`ppl 33.74`) | `3.5209` (`ppl 33.82`) | `+0.0022` (caught up) |
  | 600 | `3.2453` (`ppl 25.67`) | **`3.2349`** (`ppl 25.40`) | `-0.0104` |
  | 800 | `3.1079` (`ppl 22.37`) | **`3.0822`** (`ppl 21.81`) | `-0.0257` |
  | **1000 (best)** | `3.0904` (`ppl 21.99`) | **`3.0631`** (**`ppl 21.39`**) | **`-0.0273` (`-2.7%` ppl)** |
- **Engineering Observation:** SwiGLU started slightly slower during warmup (multiplicative gating takes a few hundred steps to align), overtook GELU by step 600, and finished `-0.0273` val loss ahead (with the gap widening at later steps — expected to grow further on a 5,000-step run). Throughput was `~42k tok/s` vs `~55k tok/s` due to 3 separate linear projections (`w_gate`, `w_up`, `w_down`) instead of 2; in production LLMs, `w_gate` and `w_up` are commonly fused into a single `Linear(d, 2 * h)` + `.chunk(2, dim=-1)`.

### 3.4 `MHA` -> `GQA` (Grouped-Query Attention)
- **Change (`model.py`, `train.py`):** Replaced `MultiHeadAttention` with `GroupedQueryAttention` supporting `num_kv_heads` (`None` defaults to `num_heads` for MHA parity). Compressed `self.k` and `self.v` outputs to `num_kv_heads * head_dim`, applied `RoPE` to `x_q` and `x_k` before expanding KV heads via `repeat_interleave(group_size, dim=1)`. Added `--num-kv-heads` CLI flag and saved it in `model_config`.
- **Parameters (`num_kv_heads=2`, 4:1 Q:KV ratio):** `5,282,816` (`-592,128` / **-10.1%** vs Step 3.3 `5,874,944`, **4x smaller KV-cache**).
- **Sanity check:** Verified `num_kv_heads = None / 8 / 2 / 1` (MHA / GQA / MQA) parameter counts (`5.87M / 5.87M / 5.28M / 5.18M`), shapes, gradients, and MPS `bf16` autocast.
- **1,001-Step Ablation Run (`checkpoints/stage3_gqa/`, `--ff-dim 704 --num-kv-heads 2`, `5m39s`) vs Step 3.3 (`SwiGLU + MHA`):**
  | Step | `SwiGLU + MHA` (`8 KV`, `5.87M`) | `SwiGLU + GQA` (`2 KV`, `5.28M`) | Delta |
  |---:|---:|---:|---:|
  | 200 | `4.6901` (`ppl 108.87`) | **`4.5229`** (`ppl 92.10`) | `-0.1672` |
  | 400 | `3.5209` (`ppl 33.82`) | **`3.5179`** (`ppl 33.71`) | `-0.0030` |
  | 600 | `3.2349` (`ppl 25.40`) | **`3.2340`** (`ppl 25.38`) | `-0.0009` |
  | 800 | `3.0822` (`ppl 21.81`) | `3.1450` (`ppl 23.22`) | `+0.0628` |
  | **1000 (best)** | **`3.0631`** (`ppl 21.39`) | `3.1116` (`ppl 22.46`) | `+0.0485` (`+1.06` ppl for **4x smaller KV-cache & -10.1% params**) |
- **Engineering Observation:** GQA with a 4:1 ratio (`8 Q / 2 KV`, matching Llama-3 8B's ratio) traded only `+0.0485` val loss while cutting total parameters by **10.1%**, shrinking KV-cache memory by **4x**, and running **+27% faster** (`~53,300 tok/s` vs `~42,000 tok/s`, `5m39s` vs `7m15s`). Compared to the `RMSNorm + pos_emb` anchor (`3.2995` / `ppl 27.10`), the full Llama block (`RMSNorm + RoPE + SwiGLU + GQA`) is still **`-0.1879` loss / `-4.64` ppl (`-17.1%`) better** with `567k` fewer parameters.

### 3.5 `KV-Cache` in `model.py` & `generate.py`
- **Change (`model.py`, `generate.py`):**
  - Added `start_pos=0` to `compute_rope_cos_sin` so decode tokens receive their exact absolute position angles `start_pos .. start_pos + T - 1`.
  - Updated `GroupedQueryAttention.forward` to accept `cached_kv`, concatenate `(k_past, v_past)` with new `(x_k, x_v)` along `dim=2` **after `RoPE` and before `repeat_interleave`** (preserving the 4x GQA memory reduction: `(B, 2, T, 32)` per layer).
  - Updated `MiniGPT.forward(..., cached_kv=None, use_cache=False)` to stay 100% backward-compatible with `train.py` (`use_cache=False` returns `logits`; `use_cache=True` returns `(logits, new_cached_kv)`), skipping causal masking when `T == 1`.
  - Updated `MiniGPT.generate` with `use_cache=True` (prefill + single-token decode) and greedy `temperature == 0` decoding.
  - Added `--no-cache` flag and synchronized `tok/s` timing (`torch.mps.synchronize` / `torch.cuda.synchronize`) to `generate.py`.
- **Equivalence Check (`checkpoints/stage3_gqa/best_model.pt`, 100 tokens, `temperature=0`):**
  - **CPU:** `exact_match = True`, `max_logit_diff = 6.68e-06`
  - **MPS:** `exact_match = True`, `max_logit_diff = 7.63e-06`
  - **Per-layer KV-cache shape:** `K = (1, 2, 111, 32)`, `V = (1, 2, 111, 32)` (4x smaller than 8-head MHA).
- **Generation Throughput Benchmark (`batch_size=1`, `5.28M` GQA Llama, Apple M4):**
  | Device | New Tokens | No Cache (`tok/s`) | With KV-Cache (`tok/s`) | Speedup |
  |---|---:|---:|---:|---:|
  | **CPU** | 100 | `0.298s` (`335.7 tok/s`) | **`0.104s` (`965.3 tok/s`)** | **2.88x** |
  | **CPU** | 200 | `1.054s` (`189.8 tok/s`) | **`0.238s` (`840.3 tok/s`)** | **4.43x** |
  | **CPU** | 400 | `2.990s` (`133.8 tok/s`) | **`0.554s` (`721.9 tok/s`)** | **5.40x** |
  | **MPS** | 100 | `0.392s` (`255.0 tok/s`) | **`0.280s` (`357.2 tok/s`)** | **1.40x** |
  | **MPS** | 200 | `1.171s` (`170.8 tok/s`) | `1.129s` (`177.1 tok/s`) | `1.04x` |
  | **MPS** | 400 | `1.790s` (`223.4 tok/s`) | `1.765s` (`226.6 tok/s`) | `1.01x` |
- **Engineering Observation (CPU vs MPS at `batch=1`):** On CPU (compute-bound), cutting generation from `O(N^2)` to `O(N)` yields up to **5.40x speedup** (`~965 tok/s` peak). On M4 MPS at `batch=1` for a tiny `5.28M` model, eager Python/Metal kernel-launch overhead (~4ms/step) dominates whether `T=1` or `T=256`, making CPU with KV-cache ~3x faster than eager MPS for single-sequence inference (whereas MPS dominates batched training `batch_size=64` by >10x). Pre-allocating a static KV-cache buffer (avoiding `torch.cat` per step) + `torch.compile` / CUDA Graphs is how production engines eliminate this launch overhead.

### Official Stage 3 Full Llama Run (5,000 steps, `bf16`, Apple M4 MPS)
- **Dataset:** TinyStories 100k train (`23,040,586` tokens) / 5k val (`1,053,311` tokens), `FastTokenizer` (`vocab=4096`).
- **Model:** Llama-style `MiniGPT` (`RMSNorm + RoPE + SwiGLU(ff=704) + GQA(8 Q / 2 KV) + Weight Tying`), 6 layers, `embed_dim=256`, `block_size=256`, `dropout=0.2` — **`5,282,816` params** (**-23.5%** vs Stage 1, **-9.7%** vs Stage 2, **4x smaller KV-cache**).
- **Training:** 5,000 steps (`~81.9M` tokens), `batch_size=64`, `grad_accum_steps=1`, `warmup_steps=200`, `lr=3e-4 -> 3e-5` (cosine), `amp_dtype=bf16`, `max_grad_norm=1.0`, `seed=42`, Apple M4 MPS (duration: `27m26s`, `~53,600 tok/s`).
- **Checkpoints:** `checkpoints/best_model.pt`, `checkpoints/metrics.csv` (Stage 2 baseline archived in `checkpoints/stage2_baseline/`).

#### Stage 1 vs Stage 2 vs Stage 3 Comparison (same 5,000-step / 81.9M-token budget)
| Metric | Stage 1 (GPT-2, `fp32`) | Stage 2 (GPT-2 + Eng, `bf16`) | Stage 3 (Llama, `bf16`) | Stage 3 vs Stage 1 |
|---|---:|---:|---:|---:|
| Parameters | 6,905,856 | 5,853,184 | **5,282,816** | **-23.5%** (`-1.62M`) |
| KV-Cache per layer | — (no cache) | — (no cache) | **4x smaller (GQA 2 KV)** | **up to 5.4x faster decode (CPU)** |
| Step 1000 `val_loss` (`ppl`) | 3.1348 (`22.98`) | 3.0011 (`20.11`) | **2.8711** (`17.66`) | `-0.2637` |
| Step 2000 `val_loss` (`ppl`) | 2.7479 (`15.61`) | 2.5823 (`13.23`) | **2.4805** (`11.95`) | Matches Stage 1 5000-step at **40% budget!** |
| Step 3000 `val_loss` (`ppl`) | 2.5810 (`13.21`) | 2.3620 (`10.61`) | **2.3163** (`10.14`) | `-0.2647` |
| Step 4000 `val_loss` (`ppl`) | 2.5072 (`12.27`) | 2.2818 (`9.79`) | **2.2554** (`9.54`) | `-0.2518` |
| **Best `val_loss`** | 2.4764 | 2.2446 | **2.1951** (step 4800) | **`-0.2813`** |
| **Best `val_ppl`** | 11.90 | 9.44 | **8.98** | **`-2.92 (-24.5%)`** |

- **Key Takeaway:** Evolving from GPT-2 to a full Llama architecture (`RMSNorm + RoPE + SwiGLU + GQA + KV-Cache`) reduced total parameters by **23.5%** (`6.91M -> 5.28M`), shrank KV-cache memory by **4x**, unlocked **2x context-length extrapolation** without fine-tuning, sped up CPU autoregressive generation by up to **5.4x** (`~965 tok/s`), and broke below **9.0 validation perplexity** (`11.90 -> 9.44 -> 8.98`, **-24.5%**) on the exact same 81.9M-token budget.
- **Generation sanity check:** Verified `generate.py` with `checkpoints/best_model.pt` (`kv_cache=True`, `774 tok/s` on CPU) produces coherent TinyStories continuations.
