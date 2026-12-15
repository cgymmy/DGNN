"""Unified optimizer, logging, checkpoint, and DDP orchestration."""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover - tensorboard is optional
    SummaryWriter = None

from ..equations.base import Equation, LossReport
from .config import TrainingConfig
from .distributed import DistributedContext


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def capture_backward(equation: Equation, model: nn.Module):
    """Capture a fixed full-mesh objective. Replay overwrites report and grads."""
    with torch.cuda.device(equation.device):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model.zero_grad(set_to_none=True)
                equation.loss(model).total.backward()
        torch.cuda.current_stream().wait_stream(stream)

        # Creating grads inside capture makes backward write the same buffers
        # on each replay. Do not clear parameter.grad between replays.
        model.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            report = equation.loss(model)
            report.total.backward()

    def replay() -> LossReport:
        graph.replay()
        return report

    return replay


class Trainer:
    def __init__(
        self,
        equation: Equation,
        model: nn.Module,
        config: TrainingConfig,
        context: DistributedContext,
    ) -> None:
        config.validate()
        if config.cuda_graph and (context.distributed or context.device.type != "cuda"):
            raise ValueError("--cuda-graph requires a single CUDA device")
        self.equation = equation
        self.config = config
        self.context = context
        self.dtype = getattr(torch, config.dtype)
        if self.dtype not in {torch.float32, torch.float64}:
            raise ValueError("dtype must be float32 or float64")
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
        self.equation.prepare(context.device, self.dtype)
        model = model.to(device=context.device, dtype=self.dtype)
        if context.distributed:
            model = DistributedDataParallel(
                model,
                device_ids=[context.local_rank] if context.device.type == "cuda" else None,
                output_device=context.local_rank if context.device.type == "cuda" else None,
            )
        self.model = model
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.adam_lr)
        self.step = 0
        self.best = float("inf")
        self.current_phase: str | None = None
        self.phase_step = 0
        self.completed_phases: list[str] = []
        run_name = config.run_name or equation.name
        self.run_dir = Path(config.output_dir) / run_name
        self.writer = None
        if context.is_main:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            if SummaryWriter is not None:
                self.writer = SummaryWriter(str(self.run_dir / "tensorboard"))
            with (self.run_dir / "metadata.json").open("w", encoding="utf-8") as handle:
                metadata = dict(equation.metadata())
                metadata["training_config"] = asdict(config)
                metadata["model"] = repr(_unwrap(self.model))
                json.dump(metadata, handle, indent=2)

    def _log(
        self, report: LossReport, elapsed: float, *, force: bool = False
    ) -> dict[str, float] | None:
        if not force and self.step % self.config.log_every != 0:
            return None
        scalars = report.scalars()
        scalars["time/elapsed_seconds"] = elapsed
        if self.context.is_main:
            summary = " ".join(f"{key}={value:.6e}" for key, value in scalars.items() if key != "time/elapsed_seconds")
            print(f"step={self.step} {summary} elapsed={elapsed:.2f}s", flush=True)
            if self.writer is not None:
                for key, value in scalars.items():
                    self.writer.add_scalar(key, value, self.step)
        return scalars

    @staticmethod
    def _named_value(report: LossReport, name: str) -> torch.Tensor:
        if name == "loss/total":
            return report.total
        prefix, separator, key = name.partition("/")
        if not separator:
            raise KeyError(name)
        values = report.terms if prefix == "loss" else report.metrics if prefix == "metric" else None
        if values is None or key not in values:
            available = ["loss/total"]
            available.extend(f"loss/{item}" for item in report.terms)
            available.extend(f"metric/{item}" for item in report.metrics)
            raise KeyError(
                f"Convergence metric '{name}' is unavailable; "
                f"choose one of {sorted(available)}"
            )
        return values[key]

    def _current_value(
        self, report: LossReport, logged: dict[str, float] | None
    ) -> float:
        name = self.config.convergence_metric
        if logged is not None and name in logged:
            return logged[name]
        # Only the selected convergence value crosses the device boundary on
        # non-logging steps.  Converting every diagnostic to a Python float
        # here would otherwise synchronize CUDA several times per iteration.
        return float(self._named_value(report, name).detach())

    def _checkpoint_payload(self) -> dict:
        return {
            "step": self.step,
            "best": self.best,
            "model": _unwrap(self.model).state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "optimizer_order": self.config.optimizer_order,
            "current_phase": self.current_phase,
            "phase_step": self.phase_step,
            "completed_phases": self.completed_phases,
            "equation": dict(self.equation.metadata()),
        }

    def save_checkpoint(self, filename: str = "latest.pt") -> None:
        if not self.context.is_main:
            return
        target = self.run_dir / filename
        temporary = target.with_suffix(target.suffix + ".tmp")
        torch.save(self._checkpoint_payload(), temporary)
        os.replace(temporary, target)

    def load_checkpoint(self, path: str | os.PathLike) -> None:
        checkpoint = torch.load(path, map_location=self.context.device)
        _unwrap(self.model).load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.step = int(checkpoint.get("step", 0))
        self.best = float(checkpoint.get("best", float("inf")))
        saved = checkpoint.get("equation", {})
        previous = saved.get("equation_config", {}).get(
            "loss_reduction", getattr(self.equation, "legacy_loss_reduction", None)
        )
        current = getattr(getattr(self.equation, "config", None), "loss_reduction", None)
        if previous and current and previous != current:
            # Best values from two differently scaled objectives are incomparable.
            self.best = float("inf")
            warnings.warn(
                f"Checkpoint loss_reduction={previous!r}, resuming with {current!r}. "
                f"Reset best score. Use --loss-reduction {previous} to keep the previous objective.",
                stacklevel=2,
            )
        self.current_phase = checkpoint.get("current_phase")
        self.phase_step = int(checkpoint.get("phase_step", 0))
        self.completed_phases = list(checkpoint.get("completed_phases", []))

    def _should_stop(self, current: float) -> bool:
        threshold = self.config.convergence_threshold
        if threshold is None:
            return False
        return current <= threshold

    def _backward_step(self):
        replay = capture_backward(self.equation, self.model) if self.config.cuda_graph else None

        def evaluate() -> LossReport:
            if replay is None:
                self.model.zero_grad(set_to_none=True)
                report = self.equation.loss(self.model)
            else:
                report = replay()
            if not torch.isfinite(report.total):
                raise FloatingPointError(f"Non-finite loss at step {self.step} during {self.current_phase}")
            if replay is None:
                report.total.backward()
            return report

        return evaluate

    def _run_adam(self, start: float) -> tuple[Optional[LossReport], bool]:
        report: Optional[LossReport] = None
        start_at = self.phase_step if self.current_phase == "adam" else 0
        self.current_phase = "adam"
        stopped = False
        evaluate = self._backward_step()
        for phase_index in range(start_at, self.config.adam_steps):
            report = evaluate()
            self.optimizer.step()
            self.step += 1
            self.phase_step = phase_index + 1
            scalars = self._log(report, time.time() - start)
            checkpoint_due = self.step % self.config.checkpoint_every == 0
            # A device-to-host scalar read synchronizes CUDA.  Inspecting and
            # saving the best value on every monotonically improving Adam step
            # previously caused one synchronization and often one filesystem
            # write per iteration.  Log/checkpoint samples are sufficient for
            # model selection; threshold-based early stopping still checks
            # every step when explicitly requested.
            current = None
            if scalars is not None or checkpoint_due or self.config.convergence_threshold is not None:
                current = self._current_value(report, scalars)
            if (scalars is not None or checkpoint_due) and current is not None and current < self.best:
                self.best = current
                self.save_checkpoint("best.pt")
            if checkpoint_due:
                self.save_checkpoint()
            should_stop = current is not None and self._should_stop(current)
            if self.context.synchronize_stop(should_stop):
                stopped = True
                break
        if not stopped:
            self.completed_phases.append("adam")
            self.current_phase = None
            self.phase_step = 0
            # The loop's report was evaluated immediately before the last
            # optimizer update.  Recompute once so returned metrics and the
            # final best checkpoint describe the actual trained parameters.
            report = self.equation.loss(self.model)
            scalars = self._log(report, time.time() - start, force=True)
            current = self._current_value(report, scalars)
            if current < self.best:
                self.best = current
                self.save_checkpoint("best.pt")
        return report, stopped

    def _run_lbfgs(self, start: float) -> LossReport:
        if self.context.distributed:
            raise RuntimeError("LBFGS is disabled under DDP; run this phase on one GPU")
        self.current_phase = "lbfgs"
        optimizer = torch.optim.LBFGS(
            self.model.parameters(),
            lr=self.config.lbfgs_lr,
            max_iter=self.config.lbfgs_steps,
            max_eval=self.config.lbfgs_max_eval or self.config.lbfgs_steps,
            history_size=min(self.config.lbfgs_history_size, self.config.lbfgs_steps),
            tolerance_grad=self.config.lbfgs_tolerance_grad,
            tolerance_change=self.config.lbfgs_tolerance_change,
            line_search_fn="strong_wolfe",
        )
        report: Optional[LossReport] = None
        closure_evaluations = 0
        evaluate = self._backward_step()

        def closure():
            nonlocal report, closure_evaluations
            report = evaluate()
            closure_evaluations += 1
            self.step += 1
            self.phase_step = closure_evaluations
            self._log(report, time.time() - start)
            return report.total

        optimizer.step(closure)
        self.completed_phases.append("lbfgs")
        self.current_phase = None
        self.phase_step = 0
        # Recompute after the accepted line-search step: the last closure may
        # have been evaluated at a rejected trial point.
        report = self.equation.loss(self.model)
        scalars = self._log(report, time.time() - start, force=True)
        current = self._current_value(report, scalars)
        if current < self.best:
            self.best = current
            self.save_checkpoint("best.pt")
        return report

    def fit(self) -> LossReport:
        start = time.time()
        report: Optional[LossReport] = None
        try:
            for phase in self.config.optimizer_order.split("-"):
                if phase in self.completed_phases:
                    continue
                if phase == "adam" and self.config.adam_steps:
                    report, stopped = self._run_adam(start)
                    if stopped:
                        break
                elif phase == "lbfgs" and self.config.lbfgs_steps:
                    report = self._run_lbfgs(start)
            if report is None:
                report = self.equation.loss(self.model)
            self.save_checkpoint()
            return report
        finally:
            if self.writer is not None:
                self.writer.close()
