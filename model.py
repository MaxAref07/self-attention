import torch
import torch.nn.functional as F
from torch import nn, mean

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / (d_k ** 0.5)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    weights = F.softmax(scores, dim=-1)
    output = weights @ V
    return output, weights

def causal_mask(seq_len, device=None):
    return torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool))

def compute_rope_cos_sin(seq_len, head_dim, device, base = 10000.0, start_pos=0):
    pair_ids = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    thetas = base ** (-pair_ids / head_dim)
    tokens = torch.arange(start_pos, seq_len + start_pos, dtype=torch.float32, device=device)
    rotations = torch.outer(tokens, thetas)
    rotations_doubled = torch.cat((rotations, rotations), dim=-1)
    sin_rotations = torch.unsqueeze(torch.unsqueeze(torch.sin(rotations_doubled), dim=0), dim=0)
    cos_rotations = torch.unsqueeze(torch.unsqueeze(torch.cos(rotations_doubled), dim=0), dim=0)

    return cos_rotations, sin_rotations

def rotate_half(x):
    half = x.shape[-1] // 2
    first_half = x[..., :half]
    second_half = x[..., half:]
    return torch.cat((-second_half, first_half), dim=-1)

def apply_rope(x, cos, sin):
    return (x * cos + rotate_half(x) * sin).type_as(x)

class GroupedQueryAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, num_kv_heads=None):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        if num_kv_heads is None:
            self.num_kv_heads = num_heads
        else:
            self.num_kv_heads = num_kv_heads
            assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"
        self.group_size = num_heads // self.num_kv_heads
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim % 2 == 0, "head_dim must be even for RoPE"

        self.q = nn.Linear(embed_dim, embed_dim)
        self.k = nn.Linear(embed_dim, self.num_kv_heads * self.head_dim)
        self.v = nn.Linear(embed_dim, self.num_kv_heads * self.head_dim)
        self.out = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, cos, sin, mask=None, cached_kv=None):
        B, T, C = x.shape
        x_q = self.q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        x_k = self.k(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        x_v = self.v(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        x_q = apply_rope(x_q, cos, sin)
        x_k = apply_rope(x_k, cos, sin)

        if cached_kv is not None:
            k_past = cached_kv[0]
            v_past = cached_kv[1]
            x_k = torch.cat((k_past, x_k), dim=2)
            x_v = torch.cat((v_past, x_v), dim=2)

        new_kv = (x_k, x_v)

        if self.group_size > 1:
            x_k = x_k.repeat_interleave(self.group_size, dim = 1)
            x_v = x_v.repeat_interleave(self.group_size, dim = 1)

        out, _ = scaled_dot_product_attention(x_q, x_k, x_v, mask=mask)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(out), new_kv

class RMSNorm(nn.Module):
    def __init__(self, embed_dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(embed_dim))
        self.eps = eps

    def forward(self, token):
        x = token.float()
        return (x * torch.rsqrt(mean(x**2, dim = -1, keepdim = True) + self.eps)).type_as(token) * self.weight

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4, ff_dim=128, dropout=0.2, num_kv_heads=None):
        super().__init__()
        self.attention = GroupedQueryAttention(embed_dim, num_heads, num_kv_heads)
        self.ff = SwiGLU(
            embed_dim, ff_dim
        )
        self.dropout = nn.Dropout(dropout)
        self.norm1 = RMSNorm(embed_dim)
        self.norm2 = RMSNorm(embed_dim)

    def forward(self, x, cos, sin, allowed_mask=None, cached_kv=None):
        attn_output, new_kv = self.attention(self.norm1(x), cos, sin, mask=allowed_mask, cached_kv=cached_kv)
        x = x + self.dropout(attn_output)
        ff_output = self.ff(self.norm2(x))
        x = x + self.dropout(ff_output)
        return x, new_kv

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
        num_kv_heads=None
    ):
        super().__init__()
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, embed_dim)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim, dropout, num_kv_heads)
            for _ in range(num_layers)
        ])

        self.ln_f = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.token_emb.weight = self.lm_head.weight
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        nn.init.normal_(self.token_emb.weight, mean=0, std=0.02)

    def forward(self, idx, cached_kv=None, use_cache=False):
        start_pos = 0
        if cached_kv is not None:
            start_pos = cached_kv[0][0].shape[2]

        B, T = idx.shape
        device = idx.device

        if T == 1:
            mask = None
        else:
            mask = causal_mask(T, device = device)

        x = self.token_emb(idx)

        cos, sin = compute_rope_cos_sin(T, self.head_dim, device=device, start_pos=start_pos)

        new_cached_kv = []
        for i, block in enumerate(self.blocks):
            layer_cache = None if cached_kv is None else cached_kv[i]
            x, new_kv = block(x, cos, sin, allowed_mask=mask, cached_kv=layer_cache)
            new_cached_kv.append(new_kv)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        if not use_cache:
            return logits
        else:
            return logits, new_cached_kv

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_token_id=None, use_cache=True, cached_kv=None):
        self.eval()
        for _ in range(max_new_tokens):
            if use_cache:
                idx_input = idx if cached_kv is None else idx[:, -1:]
                logits, cached_kv = self(idx_input, cached_kv=cached_kv, use_cache=use_cache)
            else:
                idx_cond = idx[:, -self.max_seq_len:]
                logits = self(idx_cond)

            if temperature == 0:
                next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            else:
                last_logits = logits[:, -1, :] / temperature

                if top_k is not None:
                    v, _ = torch.topk(last_logits, k=min(top_k, last_logits.size(-1)))
                    last_logits[last_logits < v[:, [-1]]] = -float("inf")

                probs = F.softmax(last_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            if eos_token_id is not None and next_token.item() == eos_token_id:
                break
            idx = torch.cat([idx, next_token], dim=1)
        return idx



class SwiGLU(nn.Module):
    def __init__(self, embed_dim, ff_dim):
        super().__init__()
        self.w_gate = nn.Linear(embed_dim, ff_dim, bias=False)
        self.w_up = nn.Linear(embed_dim, ff_dim, bias=False)
        self.w_down = nn.Linear(ff_dim, embed_dim, bias=False)
        self.SiLU = nn.SiLU()
    def forward(self, x):
        return self.w_down(self.SiLU(self.w_gate(x)) * self.w_up(x))