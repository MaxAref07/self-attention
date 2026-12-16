import os
import pickle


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
    assert vocab_size >= 256, "vocab_size must be at least 256"
    ids = list(text.encode("utf-8"))
    merges = {}
    num_merges = vocab_size - 256

    for i in range(num_merges):
        stats = get_stats(ids)
        if not stats:
            break
        pair = max(stats, key=stats.get)
        new_pair_id = 256 + i
        ids = merge(ids, pair, new_pair_id)
        merges[pair] = new_pair_id

    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), new_id in merges.items():
        vocab[new_id] = vocab[a] + vocab[b]

    return merges, vocab


def encode_bpe(text, merges):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        stats = get_stats(ids)
        min_pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if min_pair not in merges:
            break
        ids = merge(ids, min_pair, merges[min_pair])
    return ids


def decode_bpe(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


def save_bpe(merges, vocab, path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump((merges, vocab), f)


def load_bpe(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_or_train_bpe(text_path, vocab_size, save_path, train_chars=100_000):
    if os.path.exists(save_path):
        merges, vocab = load_bpe(save_path)
        print(f"BPE tokenizer loaded from {save_path} (vocab_size={len(vocab)})")
        return merges, vocab

    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    merges, vocab = train_bpe(text[:train_chars], vocab_size=vocab_size)
    save_bpe(merges, vocab, save_path)
    last_tokens = [vocab[i] for i in range(max(0, len(vocab) - 5), len(vocab))]
    print(f"BPE trained and saved to {save_path}! Last 5 tokens: {last_tokens}")
    return merges, vocab
