"""Interfaces for trainable PDE definitions.

An equation owns geometry/quadrature tensors and knows how to turn a model
prediction into differentiable loss terms.  It deliberately does not own an
optimizer, logger, checkpoint path, or training loop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Dict, Mapping

import torch
from torch import Tensor, nn


@dataclass
class LossReport:
    """Scalar objective plus detached-friendly named diagnostics."""

    total: Tensor
    terms: Dict[str, Tensor] = field(default_factory=dict)
    metrics: Dict[str, Tensor] = field(default_factory=dict)

    def scalars(self) -> dict[str, float]:
        result = {"loss/total": float(self.total.detach())}
        result.update({f"loss/{key}": float(value.detach()) for key, value in self.terms.items()})
        result.update({f"metric/{key}": float(value.detach()) for key, value in self.metrics.items()})
        return result


class Equation(ABC):
    """Contract implemented by every equation used by the generic trainer."""

    name: str
    input_dim: int
    output_dim: int = 1
    num_modules: int

    # ``replicated`` is numerically valid with DDP but each rank evaluates the
    # same deterministic weak residual. It synchronizes gradients correctly,
    # yet does not reduce per-rank computation.
    distributed_strategy: str = "replicated"

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.dtype = torch.float64

    def prepare(self, device: torch.device, dtype: torch.dtype) -> "Equation":
        self.device = device
        self.dtype = dtype
        self._prepare()
        return self

    @abstractmethod
    def _prepare(self) -> None:
        """Create quadrature, geometry, and reference tensors."""

    @abstractmethod
    def loss(self, model: nn.Module) -> LossReport:
        """Evaluate the complete differentiable training objective."""

    def metadata(self) -> Mapping[str, object]:
        metadata = {
            "equation": self.name,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "num_modules": self.num_modules,
            "distributed_strategy": self.distributed_strategy,
        }
        if hasattr(self, "config") and is_dataclass(self.config):
            metadata["equation_config"] = asdict(self.config)
        return metadata
