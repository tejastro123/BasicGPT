import os
import json
from typing import List, Optional, Tuple, Iterator

import torch
from torch.utils.data import IterableDataset, Dataset


class TextDataset(Dataset):
    def __init__(self, file_path: str, seq_len: int = 1024, overlap: float = 0.5):
        self.file_path = file_path
        self.seq_len = seq_len
        self.overlap = overlap
        self.data = self._load_data(file_path)
        self.token_boundaries = self._compute_boundaries()

    def _load_data(self, path: str) -> str:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def _compute_boundaries(self) -> List[int]:
        boundaries = []
        step = max(1, int(self.seq_len * (1 - self.overlap)))
        for i in range(0, len(self.data) - self.seq_len + 1, step):
            boundaries.append(i)
        return boundaries

    def __len__(self) -> int:
        return len(self.token_boundaries)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = self.token_boundaries[idx]
        chunk = self.data[start: start + self.seq_len + 1]
        if len(chunk) < self.seq_len + 1:
            chunk = chunk + "\n" * (self.seq_len + 1 - len(chunk))
        input_ids = torch.tensor([ord(c) for c in chunk[:-1]], dtype=torch.long)
        target_ids = torch.tensor([ord(c) for c in chunk[1:]], dtype=torch.long)
        return input_ids, target_ids


class JSONLDataset(Dataset):
    def __init__(self, file_path: str, seq_len: int = 1024, text_key: str = "text", overlap: float = 0.5):
        self.file_path = file_path
        self.seq_len = seq_len
        self.overlap = overlap
        self.text_key = text_key
        self.texts = self._load_texts(file_path)
        self.boundaries = self._compute_boundaries()

    def _load_texts(self, path: str) -> List[str]:
        texts = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if self.text_key in obj:
                        texts.append(obj[self.text_key])
                except json.JSONDecodeError:
                    continue
        return texts

    def _compute_boundaries(self) -> List[int]:
        boundaries = []
        for text in self.texts:
            step = max(1, int(self.seq_len * (1 - self.overlap)))
            for i in range(0, len(text) - self.seq_len + 1, step):
                boundaries.append((text, i))
        return boundaries

    def __len__(self) -> int:
        return len(self.boundaries)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        text, start = self.boundaries[idx]
        chunk = text[start: start + self.seq_len + 1]
        if len(chunk) < self.seq_len + 1:
            chunk = chunk + "\n" * (self.seq_len + 1 - len(chunk))
        input_ids = torch.tensor([ord(c) for c in chunk[:-1]], dtype=torch.long)
        target_ids = torch.tensor([ord(c) for c in chunk[1:]], dtype=torch.long)
        return input_ids, target_ids


class StreamingTextDataset(IterableDataset):
    def __init__(self, file_path: str, seq_len: int = 1024, chunk_size: int = 1024 * 1024):
        self.file_path = file_path
        self.seq_len = seq_len
        self.chunk_size = chunk_size

    def _read_chunks(self) -> Iterator[str]:
        with open(self.file_path, "r", encoding="utf-8") as f:
            while True:
                chunk = f.read(self.chunk_size)
                if not chunk:
                    break
                yield chunk

    def __iter__(self):
        for chunk in self._read_chunks():
            for i in range(0, len(chunk) - self.seq_len - 1, self.seq_len):
                text = chunk[i: i + self.seq_len + 1]
                if len(text) < self.seq_len + 1:
                    continue
                input_ids = torch.tensor([ord(c) for c in text[:-1]], dtype=torch.long)
                target_ids = torch.tensor([ord(c) for c in text[1:]], dtype=torch.long)
                yield input_ids, target_ids


def load_dataset(config) -> Tuple[TextDataset, Optional[TextDataset], Optional[TextDataset]]:
    if config.dataset_path is None:
        raise ValueError("dataset_path must be specified in config")

    if config.dataset_format == "jsonl":
        full_dataset = JSONLDataset(
            config.dataset_path,
            seq_len=config.seq_len_short,
            text_key="text",
        )
    elif config.dataset_format == "hf":
        from datasets import load_dataset as _load_hf_dataset
        ds = _load_hf_dataset(config.dataset_name or config.dataset_path, streaming=config.streaming)
        split = ds["train"] if "train" in ds else ds
        full_dataset = TextDataset.__new__(TextDataset)
        full_dataset.data = None
        full_dataset.seq_len = config.seq_len_short
        full_dataset.token_boundaries = []
        full_dataset._hf_dataset = split
        full_dataset._iter_idx = 0
        return full_dataset, None, None
    else:
        full_dataset = TextDataset(config.dataset_path, seq_len=config.seq_len_short)

    total = len(full_dataset)
    val_size = int(total * config.val_split)
    test_size = int(total * config.test_split)
    train_size = total - val_size - test_size

    train_dataset = torch.utils.data.Subset(full_dataset, range(train_size))
    val_dataset = torch.utils.data.Subset(full_dataset, range(train_size, train_size + val_size))
    test_dataset = torch.utils.data.Subset(full_dataset, range(train_size + val_size, total))

    return train_dataset, val_dataset, test_dataset