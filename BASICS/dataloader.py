from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Sampler, RandomSampler, SequentialSampler


class FixedBatchSampler(Sampler):
    def __init__(self, dataset, batch_size: int, shuffle: bool = True, seed: int = 42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed)
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        for i in range(0, len(indices), self.batch_size):
            yield indices[i: i + self.batch_size]

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


def build_dataloader(
    dataset,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    seed: int = 42,
) -> DataLoader:
    sampler = FixedBatchSampler(dataset, batch_size, shuffle=shuffle, seed=seed)
    return DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )


def batch_collate(batch):
    inputs = torch.stack([item[0] for item in batch])
    targets = torch.stack([item[1] for item in batch])
    return inputs, targets