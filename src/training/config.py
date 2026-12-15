"""Configuration values used by the equation-independent trainer."""

from __future__ import annotations

from dataclasses import dataclass
import sys


@dataclass
class TrainingConfig:
    adam_steps: int = 10_000
    adam_lr: float = 1e-4
    lbfgs_steps: int = 0
    lbfgs_lr: float = 1.0
    lbfgs_max_eval: int | None = None
    lbfgs_history_size: int = 50
    lbfgs_tolerance_grad: float = 1e-6
    lbfgs_tolerance_change: float = sys.float_info.epsilon
    optimizer_order: str = "lbfgs-adam"
    log_every: int = 100
    checkpoint_every: int = 1_000
    convergence_threshold: float | None = None
    convergence_metric: str = "loss/total"
    output_dir: str = "outputs"
    run_name: str | None = None
    seed: int = 1234
    dtype: str = "float64"
    cuda_graph: bool = False

    def validate(self) -> None:
        if self.adam_steps < 0 or self.lbfgs_steps < 0:
            raise ValueError("optimizer step counts must be non-negative")
        if self.adam_lr <= 0:
            raise ValueError("adam_lr must be positive")
        if self.lbfgs_lr <= 0:
            raise ValueError("lbfgs_lr must be positive")
        if self.lbfgs_max_eval is not None and self.lbfgs_max_eval < 1:
            raise ValueError("lbfgs_max_eval must be positive when provided")
        if self.lbfgs_history_size < 1:
            raise ValueError("lbfgs_history_size must be positive")
        if self.lbfgs_tolerance_grad < 0 or self.lbfgs_tolerance_change < 0:
            raise ValueError("LBFGS tolerances must be non-negative")
        if self.optimizer_order not in {"lbfgs-adam", "adam-lbfgs"}:
            raise ValueError("optimizer_order must be 'lbfgs-adam' or 'adam-lbfgs'")
        if self.log_every < 1 or self.checkpoint_every < 1:
            raise ValueError("logging/checkpoint intervals must be positive")
