import os
import json
import re
from collections import Counter
from typing import List, Optional, Tuple, Dict

import torch
import torch.nn as nn


class CharTokenizer:
    def __init__(self):
        self.vocab = list(range(256))
        self.token_to_id = {chr(i): i for i in range(256)}
        self.id_to_token = {i: chr(i) for i in range(256)}
        self.vocab_size = 256

    def encode(self, text: str) -> List[int]:
        return [ord(c) for c in text]

    def decode(self, tokens: List[int]) -> str:
        return "".join(chr(t) for t in tokens if t < 256)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"type": "char", "vocab_size": self.vocab_size}, f)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        return cls()


class WordTokenizer:
    def __init__(self):
        self.token_to_id = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        self.vocab_size = 4

    def build_vocab(self, texts: List[str]) -> None:
        words = set()
        for text in texts:
            words.update(re.findall(r'\b\w+\b', text.lower()))
        for w in sorted(words):
            if w not in self.token_to_id:
                self.token_to_id[w] = self.vocab_size
                self.id_to_token[self.vocab_size] = w
                self.vocab_size += 1

    def encode(self, text: str) -> List[int]:
        tokens = []
        for word in re.findall(r'\b\w+\b', text.lower()):
            tokens.append(self.token_to_id.get(word, self.token_to_id["<unk>"]))
        return tokens

    def decode(self, tokens: List[int]) -> str:
        words = []
        for t in tokens:
            if t in self.id_to_token:
                words.append(self.id_to_token[t])
        return " ".join(words)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"type": "word", "token_to_id": self.token_to_id}, f)

    @classmethod
    def load(cls, path: str) -> "WordTokenizer":
        with open(path, "r") as f:
            data = json.load(f)
        tok = cls()
        tok.token_to_id = data["token_to_id"]
        tok.id_to_token = {v: k for k, v in tok.token_to_id.items()}
        tok.vocab_size = len(tok.token_to_id)
        return tok


class BPETokenizer:
    def __init__(self, vocab_size: int = 50257, merges_file: Optional[str] = None):
        self.vocab_size = vocab_size
        self.merges_file = merges_file
        self.bpe_merges: List[Tuple[str, str]] = []
        self.bpe_ranks: Dict[str, int] = {}
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[str, int] = {}
        self.vocab_size_actual = 0
        self._cache: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}

    def _get_pairs(self, word: Tuple[str, ...]) -> set:
        pairs = set()
        prev_char = word[0]
        for char in word[1:]:
            pairs.add((prev_char, char))
            prev_char = char
        return pairs

    def _merge(self, word: Tuple[str, ...], pair: Tuple[str, str], idx: int) -> Tuple[str, ...]:
        new_word = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                new_word.append(pair[0] + pair[1])
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        return tuple(new_word)

    def _tokenize_word(self, word: str) -> Tuple[int, ...]:
        if word in self._cache:
            return self._cache[word]
        token_ids = []
        subword = word
        while len(subword) > 0:
            best_pair = None
            best_idx = -1
            pairs = self._get_pairs(tuple(subword))
            for pair in pairs:
                if pair in self.bpe_ranks:
                    if best_pair is None or self.bpe_ranks[pair] < self.bpe_ranks[best_pair]:
                        best_pair = pair
                        best_idx = self.bpe_ranks[pair]
            if best_pair is None:
                break
            subword = self._merge(tuple(subword), best_pair, best_idx)
            token_ids.append(self.token_to_id.get(subword, self.token_to_id.get(best_pair[0] + best_pair[1], 0)))
        if not token_ids:
            token_ids = [self.token_to_id.get(ch, self.token_to_id.get("<unk>", 0)) for ch in word]
        self._cache[word] = (tuple(token_ids), tuple(subword))
        return (tuple(token_ids), tuple(subword))

    def build_vocab_from_texts(self, texts: List[str]) -> None:
        chars = set()
        for text in texts:
            chars.update(text)
        for i, ch in enumerate(sorted(chars)):
            self.token_to_id[ch] = i
            self.id_to_token[i] = ch
        base_vocab_size = len(self.token_to_id)
        if self.merges_file and os.path.exists(self.merges_file):
            with open(self.merges_file, "r") as f:
                lines = f.readlines()
            for line in lines[1:]:
                parts = line.strip().split()
                if len(parts) == 2:
                    self.bpe_merges.append((parts[0], parts[1]))
                    self.bpe_ranks[parts[0] + parts[1]] = len(self.bpe_merges)
        else:
            word_freqs = Counter()
            for text in texts:
                for word in text.split():
                    word_freqs[word] += 1
            for word in sorted(word_freqs.keys(), key=lambda w: -word_freqs[w]):
                chars_in_word = tuple(word)
                while len(chars_in_word) > 1:
                    pairs = self._get_pairs(chars_in_word)
                    if not pairs:
                        break
                    best_pair = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
                    if best_pair in self.bpe_ranks:
                        break
                    self.bpe_merges.append(best_pair)
                    self.bpe_ranks[best_pair[0] + best_pair[1]] = len(self.bpe_merges)
                    chars_in_word = self._merge(chars_in_word, best_pair, len(self.bpe_merges))
        for i, merge in enumerate(self.bpe_merges):
            token = merge[0] + merge[1]
            if token not in self.token_to_id:
                self.token_to_id[token] = base_vocab_size + i
                self.id_to_token[base_vocab_size + i] = token
        special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>", "<mask>"]
        for st in special_tokens:
            if st not in self.token_to_id:
                self.token_to_id[st] = base_vocab_size + len(self.bpe_merges) + len([t for t in special_tokens if t not in self.token_to_id])
                self.id_to_token[self.token_to_id[st]] = st
        self.vocab_size_actual = len(self.token_to_id)

    def encode(self, text: str) -> List[int]:
        tokens = []
        for word in text.split(" "):
            if word in self.token_to_id:
                tokens.append(self.token_to_id[word])
            else:
                _, _ = self._tokenize_word(word)
                token_ids, _ = self._cache.get(word, ([self.token_to_id.get("<unk>", 0)], ()))
                tokens.extend(token_ids)
        return tokens

    def decode(self, tokens: List[int]) -> str:
        text = ""
        for t in tokens:
            if t in self.id_to_token:
                text += self.id_to_token[t]
        return text

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({
                "type": "bpe",
                "vocab_size": self.vocab_size_actual,
                "token_to_id": self.token_to_id,
                "bpe_merges": self.bpe_merges,
            }, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r") as f:
            data = json.load(f)
        tok = cls(vocab_size=data.get("vocab_size", 50257))
        tok.token_to_id = data["token_to_id"]
        tok.id_to_token = {v: k for k, v in tok.token_to_id.items()}
        tok.bpe_merges = data.get("bpe_merges", [])
        tok.bpe_ranks = {m[0] + m[1]: i + 1 for i, m in enumerate(tok.bpe_merges)}
        tok.vocab_size_actual = len(tok.token_to_id)
        return tok


class ByteLevelBPETokenizer:
    def __init__(self):
        self.vocab_size = 256
        self.token_to_id = {bytes([i]).decode("latin-1", errors="replace"): i for i in range(256)}
        self.id_to_token = {i: bytes([i]).decode("latin-1", errors="replace") for i in range(256)}
        self.vocab_size_actual = 256

    def encode(self, text: str) -> List[int]:
        return list(text.encode("latin-1", errors="replace"))

    def decode(self, tokens: List[int]) -> str:
        return bytes(tokens).decode("latin-1", errors="replace")

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"type": "byte_level_bpe", "vocab_size": self.vocab_size_actual}, f)

    @classmethod
    def load(cls, path: str) -> "ByteLevelBPETokenizer":
        return cls()


def build_tokenizer(config_type: str, vocab_size: int = 50257, merges_file: Optional[str] = None, texts: Optional[List[str]] = None):
    if config_type == "char":
        return CharTokenizer()
    if config_type == "word":
        tok = WordTokenizer()
        if texts:
            tok.build_vocab(texts)
        return tok
    if config_type == "bpe":
        tok = BPETokenizer(vocab_size=vocab_size, merges_file=merges_file)
        if texts:
            tok.build_vocab_from_texts(texts)
        return tok
    if config_type == "byte_level_bpe":
        return ByteLevelBPETokenizer()
    raise ValueError(f"Unknown tokenizer type: {config_type}")