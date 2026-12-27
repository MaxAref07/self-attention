import pytest
import torch
import torch.nn.functional as F
from model import MiniGPT, RMSNorm, compute_rope_cos_sin, apply_rope

@pytest.fixture
def tiny_model():
    torch.manual_seed(42)
    model = MiniGPT(
        vocab_size=64,
        max_seq_len=16,
        embed_dim=32,
        num_heads=4,
        num_kv_heads=2,
        ff_dim=64,
        num_layers=2,
        dropout=0.2,
    )
    model.eval()
    return model

# Check output logits and compressed kv cache shapes across MHA, GQA and MQA configs
@pytest.mark.parametrize("num_kv_heads", [None, 4, 2, 1])
def test_forward_and_kv_cache_shapes(num_kv_heads):
    # Arrange
    torch.manual_seed(0)
    batch_size, seq_len, vocab_size = 2, 8, 64
    num_heads, embed_dim, num_layers = 4, 32, 2
    expected_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
    head_dim = embed_dim // num_heads
    model = MiniGPT(
        vocab_size=vocab_size,
        max_seq_len=16,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        ff_dim=64,
        num_layers=num_layers,
        dropout=0.0,
    )
    model.eval()
    idx = torch.randint(0, vocab_size, (batch_size, seq_len))

    # Act
    with torch.no_grad():
        logits = model(idx)
        cached_logits, cached_kv = model(idx, use_cache=True)

    # Assert
    assert logits.shape == (batch_size, seq_len, vocab_size)
    assert torch.equal(logits, cached_logits)
    assert len(cached_kv) == num_layers
    for k, v in cached_kv:
        assert k.shape == (batch_size, expected_kv_heads, seq_len, head_dim)
        assert v.shape == (batch_size, expected_kv_heads, seq_len, head_dim)

# Invalid Q/KV head ratio should fail on init
def test_invalid_kv_heads_raises():
    # Arrange
    bad_kv_heads = 3

    # Act & Assert
    with pytest.raises(AssertionError):
        MiniGPT(vocab_size=64, embed_dim=32, num_heads=4, num_kv_heads=bad_kv_heads)

# Make sure changing future tokens never leaks back into earlier predictions
def test_causal_mask_no_future_leak(tiny_model):
    # Arrange
    torch.manual_seed(1)
    cut = 5
    x1 = torch.randint(0, 64, (2, 10))
    x2 = x1.clone()
    x2[:, cut:] = (x2[:, cut:] + 1) % 64

    # Act
    with torch.no_grad():
        logits1 = tiny_model(x1)
        logits2 = tiny_model(x2)

    # Assert
    assert torch.allclose(logits1[:, :cut, :], logits2[:, :cut, :], atol=1e-6)
    assert not torch.allclose(logits1[:, cut:, :], logits2[:, cut:, :], atol=1e-6)

# Greedy decoding with kv cache should produce the exact same tokens as full recompute
def test_kv_cache_generate_matches_uncached(tiny_model):
    # Arrange
    torch.manual_seed(2)
    prompt = torch.randint(0, 64, (1, 5))

    # Act
    out_cached = tiny_model.generate(prompt.clone(), max_new_tokens=8, temperature=0, use_cache=True)
    out_uncached = tiny_model.generate(prompt.clone(), max_new_tokens=8, temperature=0, use_cache=False)

    # Assert
    assert out_cached.shape == (1, 13)
    assert torch.equal(out_cached, out_uncached)

# Prefill plus single-token cached step should match logits from a full forward pass
def test_kv_cache_stepwise_forward_matches_full_pass(tiny_model):
    # Arrange
    torch.manual_seed(3)
    x = torch.randint(0, 64, (2, 10))

    # Act
    with torch.no_grad():
        full_logits = tiny_model(x)
        _, cache = tiny_model(x[:, :-1], use_cache=True)
        step_logits, _ = tiny_model(x[:, -1:], cached_kv=cache, use_cache=True)

    # Assert
    assert torch.allclose(step_logits[:, -1, :], full_logits[:, -1, :], atol=1e-5)

# Check custom RMSNorm against PyTorch F.rms_norm with random weights
def test_rmsnorm_matches_pytorch():
    # Arrange
    torch.manual_seed(4)
    dim = 32
    norm = RMSNorm(dim, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(dim))
    x = torch.randn(2, 6, dim)

    # Act
    actual = norm(x)
    expected = F.rms_norm(x, (dim,), norm.weight, eps=1e-6)

    # Assert
    assert torch.allclose(actual, expected, atol=1e-6)

# RoPE should preserve vector norms and keep dot products dependent only on relative distance
def test_rope_relative_position_and_norm():
    # Arrange
    torch.manual_seed(5)
    head_dim = 16
    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)
    cos_q1, sin_q1 = compute_rope_cos_sin(1, head_dim, device=q.device, start_pos=7)
    cos_k1, sin_k1 = compute_rope_cos_sin(1, head_dim, device=k.device, start_pos=2)
    cos_q2, sin_q2 = compute_rope_cos_sin(1, head_dim, device=q.device, start_pos=57)
    cos_k2, sin_k2 = compute_rope_cos_sin(1, head_dim, device=k.device, start_pos=52)

    # Act
    q1 = apply_rope(q, cos_q1, sin_q1)
    k1 = apply_rope(k, cos_k1, sin_k1)
    q2 = apply_rope(q, cos_q2, sin_q2)
    k2 = apply_rope(k, cos_k2, sin_k2)
    dot1 = (q1 * k1).sum()
    dot2 = (q2 * k2).sum()

    # Assert
    assert torch.allclose(q1.norm(), q.norm(), atol=1e-5)
    assert torch.allclose(dot1, dot2, atol=1e-5)

# Embedding and lm_head weights should stay tied with no output bias
def test_weight_tying(tiny_model):
    # Arrange
    emb = tiny_model.token_emb
    head = tiny_model.lm_head

    # Act
    shared = emb.weight is head.weight

    # Assert
    assert shared
    assert head.bias is None
