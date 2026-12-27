import bpe_scratch
from tokenizer import FastTokenizer, ScratchBPETokenizer

SAMPLE_CORPUS = (
    "Once upon a time, a little cat sat on a warm mat.\n"
    "The cat saw a small bird and ran to the garden!\n"
    "Once upon a time, the little cat and the bird played all day.\n"
) * 10

# Custom byte-level BPE should round-trip text with punctuation and newlines cleanly
def test_scratch_bpe_roundtrip():
    # Arrange
    sample = "Once upon a time, a cat sat!\nNext line: 123?"
    merges, vocab = bpe_scratch.train_bpe(SAMPLE_CORPUS, vocab_size=300)

    # Act
    ids = bpe_scratch.encode_bpe(sample, merges)
    decoded = bpe_scratch.decode_bpe(ids, vocab)

    # Assert
    assert decoded == sample
    assert len(ids) < len(sample.encode("utf-8"))

# Saving and reloading ScratchBPETokenizer should give the exact same token ids
def test_scratch_bpe_save_load(tmp_path):
    # Arrange
    corpus_path = tmp_path / "corpus.txt"
    save_path = tmp_path / "bpe.pkl"
    corpus_path.write_text(SAMPLE_CORPUS, encoding="utf-8")
    sample = "Once upon a time, a little cat ran!"

    # Act
    original = ScratchBPETokenizer(str(corpus_path), str(save_path), train_chars=2000, vocab_size=280)
    reloaded = ScratchBPETokenizer(str(corpus_path), str(save_path), train_chars=2000, vocab_size=280)

    # Assert
    assert save_path.exists()
    assert reloaded.vocab_size == original.vocab_size
    assert reloaded.encode(sample) == original.encode(sample)
    assert reloaded.decode(reloaded.encode(sample)) == sample

# FastTokenizer should round-trip text and keep identical encodings after save and load
def test_fast_tokenizer_roundtrip_and_save_load(tmp_path):
    # Arrange
    corpus_path = tmp_path / "corpus.txt"
    save_path = tmp_path / "fast_bpe.json"
    corpus_path.write_text(SAMPLE_CORPUS, encoding="utf-8")
    sample = "Once upon a time, a little cat sat on a mat.\nThe bird sang!"
    tok = FastTokenizer(vocab_size=128)
    tok.train([str(corpus_path)])

    # Act
    ids = tok.encode(sample)
    decoded = tok.decode(ids)
    tok.save(str(save_path))
    loaded = FastTokenizer.load(str(save_path))

    # Assert
    # HF ByteLevel pre-tokenizer adds a single leading space by default
    assert decoded == f" {sample}"
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode(sample) == ids
    assert loaded.decode(loaded.encode(sample)) == decoded
