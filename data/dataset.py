"""Dataset pipeline: load raw text, preprocess, encode, chunk into fixed-length
blocks for autoregressive LM training. Works with any tokenizer exposing
.encode(text) -> list[int] and .vocab_size.
"""
import os
import torch
from torch.utils.data import Dataset


def load_text(path_or_paths):
    """Load and concatenate one or more text files."""
    if isinstance(path_or_paths, str):
        path_or_paths = [path_or_paths]
    chunks = []
    for p in path_or_paths:
        with open(p, "r", encoding="utf-8") as f:
            chunks.append(f.read())
    return "\n".join(chunks)


def clean_text(text):
    """Light preprocessing: normalize newlines/whitespace, strip control chars."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch == "\n" or ch.isprintable())
    return text


class LMBlockDataset(Dataset):
    """Wraps a long token id sequence into fixed-length (x, y) next-token pairs."""

    def __init__(self, token_ids, block_size):
        self.block_size = block_size
        self.data = torch.tensor(token_ids, dtype=torch.long)

    def __len__(self):
        return max(0, len(self.data) - self.block_size)

    def __getitem__(self, idx):
        x = self.data[idx: idx + self.block_size]
        y = self.data[idx + 1: idx + 1 + self.block_size]
        return x, y


def build_dataset(text, tokenizer, block_size, train_split=0.9):
    """Encode raw text and split into train/val LMBlockDataset."""
    text = clean_text(text)
    ids = tokenizer.encode(text)
    n = int(len(ids) * train_split)
    train_ids, val_ids = ids[:n], ids[n:]
    train_ds = LMBlockDataset(train_ids, block_size)
    val_ds = LMBlockDataset(val_ids, block_size)
    return train_ds, val_ds


def get_batch(dataset, batch_size, device="cpu", generator=None):
    """Random batch sampler independent of DataLoader, useful for quick training loops."""
    idxs = torch.randint(0, len(dataset), (batch_size,), generator=generator)
    xs, ys = zip(*[dataset[i] for i in idxs])
    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    return x, y


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tokenizer.char_tokenizer import CharTokenizer

    sample = "hello world, this is a tiny corpus for testing the dataset pipeline." * 5
    tok = CharTokenizer.from_text(sample)
    train_ds, val_ds = build_dataset(sample, tok, block_size=16)
    print("train size:", len(train_ds), "val size:", len(val_ds))
    x, y = train_ds[0]
    print(x, y)
