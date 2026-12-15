"""Model configuration independent of any particular PDE."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from ..equations.base import Equation
from .dgnet import DGNet


@dataclass
class ModelConfig:
    architecture: str = "dgnet"
    hidden_size: int = 20
    num_layers: int = 2
    activation: str = "tanh"
    initialization: str = "legacy_normal"


def build_model(equation: Equation, config: ModelConfig) -> nn.Module:
    if config.architecture != "dgnet":
        raise ValueError(f"Unsupported architecture: {config.architecture}")
    return DGNet(
        num_modules=equation.num_modules,
        input_size=equation.input_dim,
        hidden_size=config.hidden_size,
        output_size=equation.output_dim,
        num_layers=config.num_layers,
        act=config.activation,
        initialization=config.initialization,
    )
