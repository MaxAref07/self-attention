import os
from abc import ABC, abstractmethod
import bpe_scratch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
import time

class BaseTokenizer(ABC):
    @abstractmethod
    def encode(self, text: str) -> list[int]:
        pass
    @abstractmethod
    def decode(self, ids: list[int]) -> str:
        pass
    @property
    @abstractmethod
    def vocab_size(self) -> int:
        pass

class ScratchBPETokenizer(BaseTokenizer):
    def __init__(self, text_path, save_path, train_chars, vocab_size):
        self.merges, self.vocab = bpe_scratch.load_or_train_bpe(text_path, vocab_size, save_path, train_chars)

    def encode(self, text: str) -> list[int]:
        return bpe_scratch.encode_bpe(text, merges=self.merges)

    def decode(self, ids: list[int]) -> str:
        return bpe_scratch.decode_bpe(ids, self.vocab)

    @property
    def vocab_size(self):
        return len(self.vocab)

class FastTokenizer(BaseTokenizer):
    def __init__(self, vocab_size=4096, special_tokens=["<|endoftext|>"]):
        self.tok = Tokenizer(BPE())
        self.tok.pre_tokenizer = ByteLevel()
        self.tok.decoder = ByteLevelDecoder()
        self.trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=special_tokens)

    def train(self, files: list[str]):
        self.tok.train(files, self.trainer)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def save(self, path: str):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.tok.save(path)

    @classmethod
    def load(cls, path: str):
        if os.path.exists(path):
            obj = cls()
            obj.tok = Tokenizer.from_file(path)
            return obj
        else:
            raise FileNotFoundError(f"Tokenizer not found: {path}")

    @property
    def vocab_size(self):
        return self.tok.get_vocab_size()

if __name__ == "__main__":
    with open("data/tinystories_val_5k.txt", 'r', encoding="utf-8") as f:
        sample = f.read(50000)

    fast = FastTokenizer(vocab_size=4096)
    fast.train(["data/tinystories_val_5k.txt"])
    scratch = ScratchBPETokenizer("data/tinystories_val_5k.txt", "checkpoints/bpe_tinystories_512.pkl", train_chars=50_000, vocab_size=512)

    for name, tok in [("Fast", fast), ("Scratch", scratch)]:
        start = time.perf_counter()
        ids = tok.encode(sample)
        end = time.perf_counter() - start
        ratio = len(sample) / len(ids)
        print(f"{name}: tokens={len(ids)}, ratio={ratio:.2f}, time={end:.4f}s")