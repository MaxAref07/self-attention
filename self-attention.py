import os
import torch
import torch.nn.functional as F
from torch import nn
import pickle

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / (d_k ** 0.5)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    weights = F.softmax(scores, dim=-1)
    output = weights @ V
    return output, weights

def causal_mask(seq_len):
    return torch.tril(torch.ones(seq_len, seq_len)).bool()

Q = torch.randn(1, 4, 8)
K = torch.randn(1, 4, 8)
V = torch.randn(1, 4, 8)
mask = causal_mask(seq_len=4)

output, weights = scaled_dot_product_attention(Q, K, V, mask=mask)
print(weights[0])

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q = nn.Linear(embed_dim, embed_dim)
        self.k = nn.Linear(embed_dim, embed_dim)
        self.v = nn.Linear(embed_dim, embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)
    def forward(self, x, mask = None):
        B, T, C = x.shape
        x_q = self.q(x)
        x_k = self.k(x)
        x_v = self.v(x)

        x_q = x_q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        x_k = x_k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        x_v = x_v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        out, _ = scaled_dot_product_attention(x_q, x_k, x_v, mask=mask)

        out = out.transpose(1, 2).contiguous().view(B, T, C)

        return self.out(out)

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4, ff_dim=128, dropout=0.2):
        super().__init__()
        self.attention = MultiHeadAttention(embed_dim, num_heads)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim),
        )
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x, allowed_mask=None):
        attn_output = self.attention(self.norm1(x), mask=allowed_mask)
        x = x + self.dropout(attn_output)
        ff_output = self.ff(self.norm2(x))
        x = x + self.dropout(ff_output)
        return x

class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        max_seq_len=64,
        embed_dim=64,
        num_heads=4,
        ff_dim=128,
        num_layers=2,
        dropout=0.2,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(embed_dim)

        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        device = idx.device

        positions = torch.arange(T, device=device)

        x = self.token_emb(idx) + self.pos_emb(positions)

        mask = causal_mask(T).to(device)

        for block in self.blocks:
            x = block(x, allowed_mask=mask)

        x = self.ln_f(x)

        logits = self.lm_head(x)
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len:]

            logits = self(idx_cond)

            last_logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(last_logits, k=top_k)
                last_logits[last_logits < v[:, [-1]]] = -float("Inf")

            probs = F.softmax(last_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_token], dim=1)
        return idx

with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

dataset_unique = sorted(set(text))
strtoint = {}
inttostr = {}
for i, char in enumerate(dataset_unique):
    strtoint[char] = i
    inttostr[i] = char

def encode(inputStr):
    result = []
    for inputChar in inputStr:
        result.append(strtoint[inputChar])

    return result

def decode(ids):
    result = []
    for ind in ids:
        result.append(inttostr[ind])

    return "".join(result)

def get_batch(split, batch_size, block_size):
    xs = []
    ys = []
    if split == "train":
        indices = torch.randint(len(train_data) - block_size, (batch_size,))
        for i in indices:
            xs.append(train_data[i : block_size + i])
            ys.append(train_data[i + 1 : block_size + i + 1])
        return torch.stack(xs), torch.stack(ys)
    else:
        indices = torch.randint(len(test_data) - block_size, (batch_size,))
        for i in indices:
            xs.append(test_data[i: block_size + i])
            ys.append(test_data[i + 1: block_size + 1 + i])
        return torch.stack(xs), torch.stack(ys)

def get_stats(ids):
    pairs = {}
    for pair in zip(ids, ids[1:]):
        pairs[pair] = pairs.get(pair, 0) + 1
    return pairs

def merge(ids, pair, new_id):
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids

def train_bpe(text, vocab_size):
    ids = list(text.encode("utf-8"))
    merges = {}
    num_merges = vocab_size - 256

    for i in range(num_merges):
        stats = get_stats(ids)
        pair = max(stats, key=stats.get)
        new_pair_id = 256 + i
        ids = merge(ids, pair, new_pair_id)
        merges[pair] = new_pair_id

    vocab = {i: bytes([i]) for i in range(256)}

    for (a, b), new_id in merges.items():
        vocab[new_id] = vocab[a] + vocab[b]

    return merges, vocab

def decode_bpe(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")

def encode_bpe(text, merges):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        stats = get_stats(ids)
        min_pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if min_pair not in merges:
            break
        ids = merge(ids, min_pair, merges[min_pair])
    return ids

@torch.no_grad()
def estimate_loss():
    model.eval()
    train_loss_sum = 0.0
    test_loss_sum = 0.0

    for _ in range(20):
        xb, yb = get_batch(split="train", batch_size=batch_size, block_size=block_size)
        xb, yb = xb.to(device), yb.to(device)
        logits_train = model(xb)
        train_loss_sum += F.cross_entropy(logits_train.reshape(-1, vocab_size), yb.reshape(-1)).item()

        xb_test, yb_test = get_batch(split="test", batch_size=batch_size, block_size=block_size)
        xb_test, yb_test = xb_test.to(device), yb_test.to(device)
        logits_test = model(xb_test)
        test_loss_sum += F.cross_entropy(logits_test.reshape(-1, vocab_size), yb_test.reshape(-1)).item()

    model.train()
    return train_loss_sum / 20, test_loss_sum / 20

vocab_size = 512
bpe_path = "bpe_tokenizer.pkl"

if os.path.exists(bpe_path):
    with open(bpe_path, "rb") as f:
        merges, vocab = pickle.load(f)
    print("BPE tokenizer loaded")
else:
    merges, vocab = train_bpe(text[:100_000], vocab_size=vocab_size)
    with open(bpe_path, "wb") as f:
        pickle.dump((merges, vocab), f)
    print("BPE trained and saved! Last 5 tokens:", [vocab[i] for i in range(vocab_size - 5, vocab_size)])

text_tensor = torch.tensor(encode_bpe(text, merges), dtype=torch.long)
tensor_quantile = int(0.9 * len(text_tensor))
train_data = text_tensor[:tensor_quantile]
test_data = text_tensor[tensor_quantile:]

device = "mps"

block_size = 256
batch_size = 64

model = MiniGPT(vocab_size=vocab_size, max_seq_len=block_size, embed_dim=256, num_heads=8, ff_dim=1024, num_layers=6).to(device)

if os.path.exists("weights_gpt2_bpe_big.pt"):
    model.load_state_dict(torch.load("weights_gpt2_bpe_big.pt", map_location=device, weights_only=True))
    print("Weights for gpt2 loaded")
else:
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5000, eta_min=3e-5)

    for step in range(5000):
        xb, yb = get_batch(split="train", batch_size=batch_size, block_size=block_size)
        xb, yb = xb.to(device), yb.to(device)

        logits = model(xb)

        loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1, ))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step % 200 == 0:
            train_loss, val_loss = estimate_loss()
            print(f"step {step} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f}")

    torch.save(model.state_dict(), "weights_gpt2_bpe_big.pt")
    torch.save(optimizer.state_dict(), "optimizer_gpt2_bpe_big.pt")

prompt = "ROMEO:\n"
context = torch.tensor([encode_bpe(prompt, merges)], dtype=torch.long, device=device)

for temp in [0.3, 0.8, 1.0, 2.0]:
    print(f"\n--- temperature = {temp}, top_k = 10 ---")
    out = model.generate(context, max_new_tokens=200, temperature=temp, top_k=10)
    print(decode_bpe(out[0].tolist(), vocab))