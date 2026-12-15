"""Word-level tokenizer. Splits on whitespace/punctuation, whole-word tokens."""
import json
import re
from collections import Counter

TOKEN_RE = re.compile(r"\w+|[^\w\s]")
UNK = "<unk>"
PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
SPECIALS = [PAD, UNK, BOS, EOS]


class WordTokenizer:
    def __init__(self):
        self.stoi = {}
        self.itos = {}

    @classmethod
    def from_text(cls, text, max_vocab=20000, min_freq=1):
        words = TOKEN_RE.findall(text.lower())
        counts = Counter(words)
        vocab = [w for w, c in counts.most_common(max_vocab) if c >= min_freq]
        tok = cls()
        all_tokens = SPECIALS + vocab
        tok.stoi = {w: i for i, w in enumerate(all_tokens)}
        tok.itos = {i: w for w, i in tok.stoi.items()}
        return tok

    @property
    def vocab_size(self):
        return len(self.stoi)

    def encode(self, text, add_special=False):
        words = TOKEN_RE.findall(text.lower())
        ids = [self.stoi.get(w, self.stoi[UNK]) for w in words]
        if add_special:
            ids = [self.stoi[BOS]] + ids + [self.stoi[EOS]]
        return ids

    def decode(self, ids):
        words = [self.itos.get(i, UNK) for i in ids if self.itos.get(i) not in (PAD, BOS, EOS)]
        return " ".join(words)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            itos_raw = json.load(f)
        tok = cls()
        tok.itos = {int(k): v for k, v in itos_raw.items()}
        tok.stoi = {v: k for k, v in tok.itos.items()}
        return tok


if __name__ == "__main__":
    t = WordTokenizer.from_text("the cat sat on the mat. the cat ran.")
    ids = t.encode("the cat sat")
    print(ids, t.decode(ids), t.vocab_size)
