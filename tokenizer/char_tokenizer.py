"""Character-level tokenizer. Simplest tokenizer: 1 char = 1 token."""
import json


class CharTokenizer:
    def __init__(self, vocab=None):
        self.stoi = {}
        self.itos = {}
        if vocab is not None:
            self._build(vocab)

    def _build(self, chars):
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    @classmethod
    def from_text(cls, text):
        chars = sorted(set(text))
        tok = cls()
        tok._build(chars)
        return tok

    @property
    def vocab_size(self):
        return len(self.stoi)

    def encode(self, text):
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            itos_raw = json.load(f)
        itos = {int(k): v for k, v in itos_raw.items()}
        tok = cls()
        tok.itos = itos
        tok.stoi = {v: k for k, v in itos.items()}
        return tok


if __name__ == "__main__":
    t = CharTokenizer.from_text("hello world")
    ids = t.encode("hello")
    print(ids, t.decode(ids), t.vocab_size)
