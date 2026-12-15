"""Configurable 1D elliptic weak-form DGNN equation."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from typing import Callable, Optional

import numpy as np
import torch

from .base import Equation, LossReport
from .registry import register_equation


TensorFunction = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class Poisson1DConfig:
    domain: tuple[float, float] = (0.0, 1.5)
    n_elements: int = 25
    quadrature_points: int = 20
    test_degree: int = 5
    test_basis: str = "monomial"
    loss_reduction: str = "sum"
    interface_condition: str = "state_flux"
    equation_weight: float = 1.0
    boundary_weight: float = 1.0
    interface_weight: float = 1.0


class Poisson1DWeakEquation(Equation):
    """Weak residual for ``-(k u_x)_x + c u = f``.

    ``source``, ``diffusion``, ``reaction``, boundary data, and an optional
    exact solution are injected callables.  Changing a manufactured equation
    therefore does not require changing the trainer or model code.
    """

    name = "poisson1d"
    input_dim = 1

    def __init__(
        self,
        config: Poisson1DConfig,
        source: TensorFunction,
        diffusion: TensorFunction | float = 1.0,
        reaction: TensorFunction | float = 0.0,
        left_boundary: TensorFunction | float = 0.0,
        right_boundary: TensorFunction | float = 0.0,
        exact: Optional[TensorFunction] = None,
    ) -> None:
        super().__init__()
        if config.n_elements < 1 or config.quadrature_points < 1 or config.test_degree < 0:
            raise ValueError("invalid mesh/quadrature/test-space configuration")
        if config.loss_reduction not in {"sum", "mean"}:
            raise ValueError("loss_reduction must be 'sum' or 'mean'")
        if config.interface_condition not in {"state", "state_flux"}:
            raise ValueError("interface_condition must be 'state' or 'state_flux'")
        if config.test_basis not in {
            "monomial",
            "legendre",
            "legendre_orthonormal",
        }:
            raise ValueError(
                "test_basis must be 'monomial', 'legendre', or "
                "'legendre_orthonormal'"
            )
        self.config = config
        self.source = source
        self.diffusion = diffusion
        self.reaction = reaction
        self.left_boundary = left_boundary
        self.right_boundary = right_boundary
        self.exact = exact
        self.num_modules = config.n_elements

    def _tensor_function(self, function_or_value, x):
        value = function_or_value(x) if callable(function_or_value) else function_or_value
        return torch.as_tensor(value, dtype=self.dtype, device=self.device).expand_as(x)

    def _prepare(self) -> None:
        cfg = self.config
        a, b = cfg.domain
        nodes = np.linspace(a, b, cfg.n_elements + 1)
        centers = 0.5 * (nodes[:-1] + nodes[1:])
        sizes = np.diff(nodes)
        reference, reference_weights = np.polynomial.legendre.leggauss(cfg.quadrature_points)
        interior = 0.5 * (reference[None, :] + 1.0) * sizes[:, None] + nodes[:-1, None]
        weights = 0.5 * reference_weights[None, :] * sizes[:, None]
        mesh = np.empty((cfg.n_elements, cfg.quadrature_points + 2))
        mesh[:, 0], mesh[:, -1], mesh[:, 1:-1] = nodes[:-1], nodes[1:], interior

        self.nodes = torch.as_tensor(nodes, dtype=self.dtype, device=self.device)
        self.centers = torch.as_tensor(centers, dtype=self.dtype, device=self.device)
        self.sizes = torch.as_tensor(sizes, dtype=self.dtype, device=self.device)
        self.mesh = torch.as_tensor(mesh[..., None], dtype=self.dtype, device=self.device)
        self.weights = torch.as_tensor(weights, dtype=self.dtype, device=self.device)

        xi = 2.0 * (self.mesh[..., 0] - self.centers[:, None]) / self.sizes[:, None]
        if cfg.test_basis == "monomial":
            values, derivatives = [], []
            for degree in range(cfg.test_degree + 1):
                values.append(xi**degree)
                if degree == 0:
                    derivatives.append(torch.zeros_like(xi))
                else:
                    derivatives.append(
                        degree
                        * xi ** (degree - 1)
                        * 2.0
                        / self.sizes[:, None]
                    )
            self.test_values = torch.stack(values)
            self.test_derivatives = torch.stack(derivatives)
        else:
            # Stable PyTorch recurrence for P_n and dP_n/dxi.  All basis
            # tensors stay on the configured device and dtype.
            values = [torch.ones_like(xi)]
            reference_derivatives = [torch.zeros_like(xi)]
            if cfg.test_degree >= 1:
                values.append(xi)
                reference_derivatives.append(torch.ones_like(xi))
            for degree in range(1, cfg.test_degree):
                values.append(
                    (
                        (2 * degree + 1) * xi * values[degree]
                        - degree * values[degree - 1]
                    )
                    / (degree + 1)
                )
                reference_derivatives.append(
                    (
                        (2 * degree + 1)
                        * (
                            values[degree]
                            + xi * reference_derivatives[degree]
                        )
                        - degree * reference_derivatives[degree - 1]
                    )
                    / (degree + 1)
                )
            self.test_values = torch.stack(values)
            self.test_derivatives = (
                torch.stack(reference_derivatives)
                * 2.0
                / self.sizes[None, :, None]
            )
            if cfg.test_basis == "legendre_orthonormal":
                degrees = torch.arange(
                    cfg.test_degree + 1,
                    dtype=self.dtype,
                    device=self.device,
                )
                scales = torch.sqrt(
                    (2.0 * degrees[:, None] + 1.0)
                    / self.sizes[None, :]
                )[..., None]
                self.test_values = self.test_values * scales
                self.test_derivatives = self.test_derivatives * scales

        # Coefficients and targets are evaluated on a fixed mesh.  Caching
        # them removes repeated trigonometric and scalar-expansion kernels
        # without changing their values or the optimization objective.
        x = self.mesh[..., 0]
        self.diffusion_values = self._tensor_function(self.diffusion, x)
        self.reaction_values = self._tensor_function(self.reaction, x)
        self.source_values = self._tensor_function(self.source, x[:, 1:-1])
        self.left_boundary_value = self._tensor_function(
            self.left_boundary, x[0, 0]
        )
        self.right_boundary_value = self._tensor_function(
            self.right_boundary, x[-1, -1]
        )
        self.exact_values = self.exact(x) if self.exact is not None else None

    def loss(self, model) -> LossReport:
        coordinates = self.mesh.detach().clone().requires_grad_(True)
        prediction = model(coordinates)
        gradient = torch.autograd.grad(
            prediction,
            coordinates,
            torch.ones_like(prediction),
            create_graph=True,
        )[0][..., 0]
        x = coordinates[..., 0]
        diffusion = self.diffusion_values
        reaction = self.reaction_values
        source = self.source_values

        physical_flux = diffusion * gradient
        boundary_form = (
            physical_flux[None, :, -1] * self.test_values[:, :, -1]
            - physical_flux[None, :, 0] * self.test_values[:, :, 0]
        )
        interior = torch.sum(
            (
                physical_flux[None, :, 1:-1] * self.test_derivatives[:, :, 1:-1]
                + reaction[None, :, 1:-1]
                * prediction[None, :, 1:-1, 0]
                * self.test_values[:, :, 1:-1]
                - source[None] * self.test_values[:, :, 1:-1]
            )
            * self.weights[None],
            dim=-1,
        ) - boundary_form
        reduce = torch.sum if self.config.loss_reduction == "sum" else torch.mean
        equation_loss = reduce(interior.square())

        left_value = self.left_boundary_value
        right_value = self.right_boundary_value
        boundary_loss = (prediction[0, 0, 0] - left_value).square() + (
            prediction[-1, -1, 0] - right_value
        ).square()

        if self.num_modules == 1:
            interface_loss = prediction.new_zeros(())
        else:
            jump_u = prediction[:-1, -1, 0] - prediction[1:, 0, 0]
            interface_penalty = jump_u.square()
            if self.config.interface_condition == "state_flux":
                jump_flux = physical_flux[:-1, -1] - physical_flux[1:, 0]
                interface_penalty = interface_penalty + jump_flux.square()
            interface_loss = reduce(interface_penalty)
        total = (
            self.config.equation_weight * equation_loss
            + self.config.boundary_weight * boundary_loss
            + self.config.interface_weight * interface_loss
        )
        metrics = {
            "conservation_rms": torch.sqrt(torch.mean(interior[0].square())),
            "conservation_max": torch.max(torch.abs(interior[0])),
        }
        if self.exact_values is not None:
            difference = prediction[..., 0] - self.exact_values
            metrics.update(
                mse=torch.mean(difference.square()),
                max_error=torch.max(torch.abs(difference)),
            )
        return LossReport(
            total,
            {"equation": equation_loss, "boundary": boundary_loss, "interface": interface_loss},
            metrics,
        )


@register_equation("poisson1d")
def manufactured_poisson1d(**kwargs) -> Poisson1DWeakEquation:
    config = Poisson1DConfig(**kwargs)
    omega = 15.0 * pi
    return Poisson1DWeakEquation(
        config,
        source=lambda x: 2.0 * omega * torch.sin(omega * x) + omega**2 * x * torch.cos(omega * x),
        exact=lambda x: x * torch.cos(omega * x),
    )
