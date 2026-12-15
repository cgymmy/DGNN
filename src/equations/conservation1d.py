"""Configurable 1+1D scalar conservation-law weak equation."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from typing import Callable, Optional

import numpy as np
import torch

from .base import Equation, LossReport
from .registry import register_equation


@dataclass
class ConservationLaw1DConfig:
    domain: tuple[float, float] = (0.0, 2.0 * pi)
    time_domain: tuple[float, float] = (0.0, 1.5)
    n_elements: int = 11
    # Legacy N_t=30 creates N_t+1 temporal samples.
    time_points: int = 31
    quadrature_points: int = 30
    test_degree: int = 3
    test_basis: str = "monomial"
    loss_reduction: str = "sum"
    interface_condition: str = "state"
    periodic_condition: str = "state_derivative"
    equation_weight: float = 1.0
    initial_weight: float = 1.0
    interface_weight: float = 1.0
    periodic_weight: float = 1.0


class ConservationLaw1DWeakEquation(Equation):
    """Weak residual for ``u_t + d F(u)/dx = s(x,t)``.

    The model has one spatial subnetwork per element and accepts ``(x,t)``.
    Interface and periodic penalties are configurable so the legacy objective
    and alternative physical-flux continuity objectives can be compared under
    the same trainer.
    """

    name = "conservation1d"
    input_dim = 2

    def __init__(
        self,
        config: ConservationLaw1DConfig,
        flux: Callable[[torch.Tensor], torch.Tensor],
        initial: Callable[[torch.Tensor], torch.Tensor],
        source: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | float = 0.0,
        exact: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        periodic: bool = True,
    ) -> None:
        super().__init__()
        if config.test_basis not in {"monomial", "legendre"}:
            raise ValueError("test_basis must be 'monomial' or 'legendre'")
        if config.loss_reduction not in {"sum", "mean"}:
            raise ValueError("loss_reduction must be 'sum' or 'mean'")
        if config.interface_condition not in {
            "state", "state_flux", "state_gradient"
        }:
            raise ValueError(
                "interface_condition must be 'state', 'state_flux', or "
                "'state_gradient'"
            )
        if config.periodic_condition not in {
            "state", "state_flux", "state_derivative"
        }:
            raise ValueError(
                "periodic_condition must be 'state', 'state_flux', or "
                "'state_derivative'"
            )
        self.config = config
        self.flux = flux
        self.initial = initial
        self.source = source
        self.exact = exact
        self.periodic = periodic
        self.num_modules = config.n_elements

    def _prepare(self) -> None:
        cfg = self.config
        if min(cfg.n_elements, cfg.time_points, cfg.quadrature_points) < 1:
            raise ValueError("mesh and quadrature counts must be positive")
        nodes = np.linspace(*cfg.domain, cfg.n_elements + 1)
        centers = 0.5 * (nodes[:-1] + nodes[1:])
        sizes = np.diff(nodes)
        times = np.linspace(*cfg.time_domain, cfg.time_points)
        reference, reference_weights = np.polynomial.legendre.leggauss(cfg.quadrature_points)
        interior = 0.5 * (reference[None] + 1.0) * sizes[:, None] + nodes[:-1, None]
        xmesh = np.empty((cfg.n_elements, cfg.quadrature_points + 2))
        xmesh[:, 0], xmesh[:, -1], xmesh[:, 1:-1] = nodes[:-1], nodes[1:], interior
        mesh = np.empty((cfg.n_elements, cfg.time_points, cfg.quadrature_points + 2, 2))
        for element in range(cfg.n_elements):
            xx, tt = np.meshgrid(xmesh[element], times)
            mesh[element] = np.stack((xx, tt), axis=-1)
        self.mesh = torch.as_tensor(mesh, dtype=self.dtype, device=self.device)
        self.xmesh = torch.as_tensor(xmesh, dtype=self.dtype, device=self.device)
        self.weights = torch.as_tensor(
            0.5 * reference_weights[None] * sizes[:, None], dtype=self.dtype, device=self.device
        )
        centers_t = torch.as_tensor(centers, dtype=self.dtype, device=self.device)
        sizes_t = torch.as_tensor(sizes, dtype=self.dtype, device=self.device)
        xi = 2.0 * (self.xmesh - centers_t[:, None]) / sizes_t[:, None]
        values, reference_derivatives = [torch.ones_like(xi)], [torch.zeros_like(xi)]
        if cfg.test_basis == "monomial":
            for degree in range(1, cfg.test_degree + 1):
                values.append(xi**degree)
                reference_derivatives.append(degree * xi ** (degree - 1))
        else:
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
                        * (values[degree] + xi * reference_derivatives[degree])
                        - degree * reference_derivatives[degree - 1]
                    )
                    / (degree + 1)
                )
        self.test_values = torch.stack(values)
        self.test_derivatives = (
            torch.stack(reference_derivatives) * 2.0 / sizes_t[None, :, None]
        )
        x = self.mesh[..., 0]
        t = self.mesh[..., 1]
        self.source_values = self._source(x, t)
        initial = self.initial(self.xmesh)
        self.initial_values = torch.as_tensor(
            initial, dtype=self.dtype, device=self.device
        ).expand_as(self.xmesh)

    def _source(self, x, t):
        value = self.source(x, t) if callable(self.source) else self.source
        return torch.as_tensor(value, dtype=self.dtype, device=self.device).expand_as(x)

    def interface_loss(self, prediction, physical_flux, spatial_gradient=None):
        if self.num_modules == 1:
            return prediction.new_zeros(())
        state_jump = prediction[:-1, :, -1] - prediction[1:, :, 0]
        penalty = state_jump.square()
        if self.config.interface_condition == "state_flux":
            flux_jump = physical_flux[:-1, :, -1] - physical_flux[1:, :, 0]
            penalty = penalty + flux_jump.square()
        elif self.config.interface_condition == "state_gradient":
            if spatial_gradient is None:
                raise ValueError(
                    "spatial_gradient is required for state_gradient interfaces"
                )
            gradient_jump = (
                spatial_gradient[:-1, :, -1]
                - spatial_gradient[1:, :, 0]
            )
            penalty = penalty + gradient_jump.square()
        reduce = torch.sum if self.config.loss_reduction == "sum" else torch.mean
        return reduce(penalty)

    def loss(self, model) -> LossReport:
        cfg = self.config
        coordinates = self.mesh.detach().clone().requires_grad_(True)
        prediction = model(coordinates)[..., 0]
        gradient = torch.autograd.grad(
            prediction, coordinates, torch.ones_like(prediction), create_graph=True
        )[0]
        time_derivative = gradient[..., 1]
        physical_flux = self.flux(prediction)
        source = self.source_values

        boundary_form = (
            physical_flux[None, :, :, -1] * self.test_values[:, :, None, -1]
            - physical_flux[None, :, :, 0] * self.test_values[:, :, None, 0]
        )
        residual = torch.sum(
            (
                time_derivative[None, :, :, 1:-1] * self.test_values[:, :, None, 1:-1]
                - physical_flux[None, :, :, 1:-1] * self.test_derivatives[:, :, None, 1:-1]
                - source[None, :, :, 1:-1] * self.test_values[:, :, None, 1:-1]
            )
            * self.weights[None, :, None],
            dim=-1,
        ) + boundary_form
        reduce = torch.sum if self.config.loss_reduction == "sum" else torch.mean
        equation_loss = reduce(residual.square())
        initial_loss = reduce((prediction[:, 0] - self.initial_values).square())
        interface_loss = self.interface_loss(
            prediction, physical_flux, gradient[..., 0]
        )
        if self.periodic:
            periodic_penalty = (
                prediction[0, :, 0] - prediction[-1, :, -1]
            ).square()
            if cfg.periodic_condition == "state_flux":
                periodic_penalty = periodic_penalty + (
                    physical_flux[0, :, 0] - physical_flux[-1, :, -1]
                ).square()
            elif cfg.periodic_condition == "state_derivative":
                periodic_penalty = periodic_penalty + (
                    gradient[0, :, 0, 0] - gradient[-1, :, -1, 0]
                ).square()
            periodic_loss = reduce(periodic_penalty)
        else:
            periodic_loss = torch.zeros((), dtype=self.dtype, device=self.device)
        total = (
            cfg.equation_weight * equation_loss
            + cfg.initial_weight * initial_loss
            + cfg.interface_weight * interface_loss
            + cfg.periodic_weight * periodic_loss
        )
        metrics = {
            "conservation_rms": torch.sqrt(torch.mean(residual[0].square())),
            "conservation_max": torch.max(torch.abs(residual[0])),
        }
        if self.exact is not None:
            exact = self.exact(coordinates[..., 0], coordinates[..., 1])
            difference = prediction - exact
            metrics.update(
                mse=torch.mean(difference.square()),
                max_error=torch.max(torch.abs(difference)),
            )
        return LossReport(
            total,
            {
                "equation": equation_loss,
                "initial": initial_loss,
                "interface": interface_loss,
                "periodic": periodic_loss,
            },
            metrics,
        )


@register_equation("burgers1d")
def burgers1d(**kwargs) -> ConservationLaw1DWeakEquation:
    config = ConservationLaw1DConfig(**kwargs)
    equation = ConservationLaw1DWeakEquation(
        config,
        flux=lambda u: 0.5 * u.square(),
        initial=lambda x: torch.sin(x) + 0.5,
        periodic=True,
    )
    equation.name = "burgers1d"
    return equation
