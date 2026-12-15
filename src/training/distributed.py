"""Distributed runtime utilities based on torchrun environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DistributedContext:
    device: torch.device
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    initialized_here: bool = False

    @property
    def distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @classmethod
    def from_environment(cls, device_request: str = "auto") -> "DistributedContext":
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if world_size > 1:
            if torch.cuda.is_available() and device_request != "cpu":
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                backend = "nccl"
            else:
                device = torch.device("cpu")
                backend = "gloo"
            initialized_here = not dist.is_initialized()
            if initialized_here:
                dist.init_process_group(backend=backend, init_method="env://")
            return cls(device, rank, local_rank, world_size, initialized_here)

        if device_request == "auto":
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device_request)
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", 0)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        return cls(device)

    def synchronize_stop(self, stop: bool) -> bool:
        if not self.distributed:
            return stop
        flag = torch.tensor(int(stop), dtype=torch.int32, device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def close(self) -> None:
        if self.initialized_here and dist.is_initialized():
            dist.destroy_process_group()
