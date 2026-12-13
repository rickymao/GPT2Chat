import os
from pathlib import Path

import numpy as np
import torch

volume_path = Path("/data")


# Dataloader that loads data sequentially from a dataset
class DataLoader:
    def __init__(
        self,
        data_dir: str,
        batch_size: int,
        context_length: int,
        rank: int,
        world_size: int,
        load_masks: bool = False,
        is_master: bool = True,
        split: str = "train",
    ) -> None:
        """
        loads data into batches and returns each batch. If you set load_mask, then it will return (x,y,mask)
        """
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.load_masks = load_masks
        self.split = split
        assert split in ("train", "val")
        self.context_length = context_length
        self.idx = (
            self.rank * self.context_length * self.batch_size
        )  # track where are we in the dataset
        self.data_dir = Path(data_dir)
        shards = os.listdir(self.data_dir)
        self.shards = sorted(f for f in shards if f.endswith(".bin") and split in f and not f.startswith("mask_"))
        assert len(self.shards) > 0
        self.mask_shards = ["mask_" + sh for sh in self.shards] if load_masks else []
        self.curr_shard = 0
        if is_master:
            print(f"Loaded {len(self.shards)} data shards")

    def reset(self):
        self.curr_shard = 0
        self.idx = self.rank * self.context_length * self.batch_size

    def next_batch(self):
        """
        return the next batch in the current shard. If load_mask is true, load the mask's for the batch
        in the same shard's masks.
        """
        path = self.data_dir / self.shards[self.curr_shard]
        ds = np.memmap(path, dtype=np.uint16, mode="r")
        # take batch_size * context_length + 1
        raw_data = ds[self.idx : self.idx + (self.batch_size * self.context_length) + 1]
        raw_data = torch.tensor(raw_data, dtype=torch.long)
        mask_data = None
        if self.load_masks:
            mask_path = self.data_dir / self.mask_shards[self.curr_shard]
            mask_ds = np.memmap(mask_path, dtype=np.uint16, mode="r")
            mask_data = torch.tensor(mask_ds[
                self.idx : self.idx + (self.batch_size * self.context_length) + 1
            ], dtype=torch.bool)
        x = raw_data[:-1].view(self.batch_size, self.context_length)
        y = raw_data[1:].view(self.batch_size, self.context_length)
        mask = mask_data[:-1].view(self.batch_size, self.context_length) if mask_data is not None else None

        # next batch start from where the last target since we don't use the last target to predict and learn
        self.idx = (
            self.idx
            + self.batch_size
            * self.context_length
            * self.world_size  # move to the next amount such that each process don't use the same batches
        )

        # if next idx can't select enough examples go to next shard
        if self.idx > (
            len(ds) - (self.batch_size * self.context_length * self.world_size + 1)
        ):
            self.curr_shard = (self.curr_shard + 1) % len(self.shards)
            self.idx = self.rank * self.context_length * self.batch_size
        return (x, y, mask)
