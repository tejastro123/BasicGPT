"""Byte Pair Encoding tokenizer, trained from scratch (no external tokenizer libs).

Algorithm:
1. Start corpus as sequences of UTF-8 bytes (or chars) split into words.
2. Repeatedly find most frequent adjacent symbol pair, merge into new symbol.
3. Stop after `num_merges` merges or no pairs left.
"""
import json
import re
from collections import Counter

END_OF_WORD = "</w>"


class BPETokenizer:
    def __init__(self):
        self.merges = []          # ordered list of merged pairs (tuple -> priority by index)
        self.merge_ranks = {}
        self.vocab_stoi = {}
        self.vocab_itos = {}

    # ---------- training ----------
    @staticmethod
    def _word_freqs(text):
        words = re.findall(r"\S+", text)
        freqs = Counter(words)
        # represent each word as tuple of chars + end-of-word marker
        return {tuple(list(w) + [END_OF_WORD]): c for w, c in freqs.items()}

    @staticmethod
    def _get_pair_counts(word_freqs):
        pairs = Counter()
        for word, freq in word_freqs.items():
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += freq
        return pairs

    @staticmethod
    def _merge_word_freqs(word_freqs, pair):
        a, b = pair
        merged = a + b
        new_freqs = {}
        for word, freq in word_freqs.items():
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_freqs[tuple(new_word)] = new_freqs.get(tuple(new_word), 0) + freq
        return new_freqs

    def train(self, text, num_merges=1000, verbose=False):
        word_freqs = self._word_freqs(text)
        merges = []
        for step in range(num_merges):
            pair_counts = self._get_pair_counts(word_freqs)
            if not pair_counts:
                break
            best_pair = max(pair_counts, key=pair_counts.get)
            word_freqs = self._merge_word_freqs(word_freqs, best_pair)
            merges.append(best_pair)
            if verbose and step % 100 == 0:
                print(f"merge {step}: {best_pair} (count={pair_counts[best_pair]})")

        self.merges = merges
        self.merge_ranks = {pair: i for i, pair in enumerate(merges)}

        # build final vocab from resulting symbols
        symbols = set()
        for word in word_freqs:
            symbols.update(word)
        base_chars = set(ch for w in word_freqs for ch in w if ch != END_OF_WORD)
        symbols.update(base_chars)
        symbols.add(END_OF_WORD)
        specials = ["<pad>", "<unk>", "<bos>", "<eos>"]
        all_tokens = specials + sorted(symbols)
        self.vocab_stoi = {t: i for i, t in enumerate(all_tokens)}
        self.vocab_itos = {i: t for t, i in self.vocab_stoi.items()}

    # ---------- encoding ----------
    def _bpe_word(self, word_chars):
        word = tuple(list(word_chars) + [END_OF_WORD])
        if len(word) == 1:
            return word
        pairs = set(zip(word, word[1:]))
        while True:
            candidate = None
            best_rank = None
            for pair in pairs:
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    candidate = pair
            if candidate is None:
                break
            a, b = candidate
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = set(zip(word, word[1:]))
        return word

    def encode(self, text):
        ids = []
        for word in re.findall(r"\S+", text):
            symbols = self._bpe_word(word)
            for s in symbols:
                ids.append(self.vocab_stoi.get(s, self.vocab_stoi["<unk>"]))
        return ids

    def decode(self, ids):
        symbols = [self.vocab_itos.get(i, "<unk>") for i in ids]
        text = "".join(symbols).replace(END_OF_WORD, " ")
        return text.strip()

    @property
    def vocab_size(self):
        return len(self.vocab_stoi)

    # ---------- persistence ----------
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "merges": self.merges,
                "vocab_itos": self.vocab_itos,
            }, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        tok = cls()
        tok.merges = [tuple(p) for p in d["merges"]]
        tok.merge_ranks = {pair: i for i, pair in enumerate(tok.merges)}
        tok.vocab_itos = {int(k): v for k, v in d["vocab_itos"].items()}
        tok.vocab_stoi = {v: k for k, v in tok.vocab_itos.items()}
        return tok


if __name__ == "__main__":
    corpus = "low lower lowest newer newest wide widest"
    bpe = BPETokenizer()
    bpe.train(corpus, num_merges=20)
    ids = bpe.encode("lowest newer")
    print(ids)
    print(bpe.decode(ids))
    print("vocab size:", bpe.vocab_size)
