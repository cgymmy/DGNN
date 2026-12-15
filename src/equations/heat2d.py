"""Space-time weak DGNN equation for the two-dimensional heat equation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch

from .base import LossReport
from .poisson2d import Poisson2DConfig, Poisson2DWeakEquation
from .registry import register_equation


@dataclass
class Heat2DConfig(Poisson2DConfig):
    # Preserve the historical space-time objective.
    loss_reduction: str = field(default="mean", kw_only=True)
    time_domain: tuple[float, float] = (0.0, 1.0)
    time_points: int = 11
    initial_weight: float = 1.0


class Heat2DWeakEquation(Poisson2DWeakEquation):
    """Weak residual for ``u_t - div(k grad u) = f``.

    Space is decomposed into triangular neural modules. Time is sampled at a
    fixed tensor grid, while every spatial weak moment is enforced at every
    sampled time. The diffusion term is integrated by parts once.
    """

    name = "heat2d"
    input_dim = 3

    def __init__(
        self,
        config: Heat2DConfig,
        source: Callable,
        initial: Callable,
        diffusion: Callable | float = 1.0,
        boundary_value: Callable | float = 0.0,
        exact: Optional[Callable] = None,
        static_data: bool = False,
    ) -> None:
        if config.time_points < 2:
            raise ValueError("time_points must be at least two")
        super().__init__(
            config,
            source=lambda x, y: torch.zeros_like(x),
            diffusion=diffusion,
            boundary_value=boundary_value,
            exact=None,
            static_data=static_data,
        )
        self.config = config
        self.space_time_source = source
        self.initial = initial
        self.space_time_exact = exact

    def _prepare_mesh(self) -> None:
        super()._prepare_mesh()
        spatial_mesh = self.mesh
        times = torch.linspace(
            *self.config.time_domain,
            self.config.time_points,
            dtype=self.dtype,
            device=self.device,
        )
        spatial = spatial_mesh[:, None].expand(
            -1, self.config.time_points, -1, -1
        )
        temporal = times[None, :, None, None].expand(
            self.num_modules, -1, spatial_mesh.shape[1], 1
        )
        self.mesh = torch.cat((spatial, temporal), dim=-1)
        self.times = times

    def _space_time_value(self, function_or_value, x, y, t):
        value = (
            function_or_value(x, y, t)
            if callable(function_or_value)
            else function_or_value
        )
        return torch.as_tensor(
            value, dtype=self.dtype, device=self.device
        ).expand_as(x)

    def _fields(self, coordinates):
        x, y, t = coordinates.unbind(dim=-1)
        volume = slice(0, self.n_volume)
        return (
            self._coefficient(self.diffusion, x, y),
            self._space_time_value(
                self.space_time_source, x[..., volume], y[..., volume], t[..., volume]
            ),
            self._space_time_value(
                self.initial, x[:, 0, volume], y[:, 0, volume], t[:, 0, volume]
            ),
            self.space_time_exact(x, y, t) if self.space_time_exact is not None else None,
        )

    def loss(self, model) -> LossReport:
        cfg = self.config
        coordinates = self.mesh.detach().clone().requires_grad_(True)
        prediction = model(self.model_input(coordinates))[..., 0]
        gradient = torch.autograd.grad(
            prediction,
            coordinates,
            torch.ones_like(prediction),
            create_graph=True,
        )[0]
        x, y = coordinates[..., 0], coordinates[..., 1]
        diffusion, source, initial_target, exact = self._fixed_fields or self._fields(coordinates)
        spatial_gradient = gradient[..., :2]
        time_derivative = gradient[..., 2]
        flux = diffusion[..., None] * spatial_gradient

        volume_slice = slice(0, self.n_volume)
        u_t_volume = time_derivative[:, :, volume_slice]
        flux_volume = flux[:, :, volume_slice]
        volume_residual = torch.sum(
            (
                u_t_volume[None] * self.test_volume[:, None, None]
                + torch.sum(
                    flux_volume[None]
                    * self.test_gradient_volume[:, :, None],
                    dim=-1,
                )
                - source[None] * self.test_volume[:, None, None]
            )
            * self.volume_weights[None, :, None],
            dim=-1,
        )

        u_edges = prediction[:, :, self.n_volume :].reshape(
            self.num_modules, cfg.time_points, 3, self.n_edge
        )
        flux_edges = flux[:, :, self.n_volume :].reshape(
            self.num_modules, cfg.time_points, 3, self.n_edge, 2
        )
        x_edges = x[:, :, self.n_volume :].reshape(
            self.num_modules, cfg.time_points, 3, self.n_edge
        )
        y_edges = y[:, :, self.n_volume :].reshape(
            self.num_modules, cfg.time_points, 3, self.n_edge
        )
        normal_flux = torch.sum(
            flux_edges * self.normals[:, None, :, None], dim=-1
        )
        boundary_form = torch.sum(
            normal_flux[None]
            * self.test_edges[:, None, None]
            * self.edge_weights[None, :, None],
            dim=(-1, -2),
        )
        weak_residual = volume_residual - boundary_form
        equation_loss = self.reduce_weak_residual(weak_residual)

        interface_loss, boundary_loss = self._edge_losses(
            u_edges, flux_edges, x_edges, y_edges
        )
        initial_loss = (
            prediction[:, 0, volume_slice] - initial_target
        ).square().mean()
        total = (
            cfg.equation_weight * equation_loss
            + cfg.interface_weight * interface_loss
            + cfg.boundary_weight * boundary_loss
            + cfg.initial_weight * initial_loss
        )

        metrics = {
            "conservation_rms": torch.sqrt(
                torch.mean(weak_residual[0].square())
            ),
            "conservation_max": torch.max(torch.abs(weak_residual[0])),
        }
        if exact is not None:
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
                "boundary": boundary_loss,
            },
            metrics,
        )


@register_equation("heat2d")
def manufactured_heat2d(**kwargs) -> Heat2DWeakEquation:
    config = Heat2DConfig(**kwargs)

    def exact(x, y, t):
        return (
            torch.sin(2.0 * torch.pi * x)
            * torch.sin(2.0 * torch.pi * y)
            * torch.cos(torch.pi * t)
        )

    def source(x, y, t):
        return (
            torch.pi
            * (-torch.sin(torch.pi * t) + 8.0 * torch.pi * torch.cos(torch.pi * t))
            * torch.sin(2.0 * torch.pi * x)
            * torch.sin(2.0 * torch.pi * y)
        )

    return Heat2DWeakEquation(
        config,
        source=source,
        initial=lambda x, y, t: exact(x, y, torch.zeros_like(t)),
        exact=exact,
        static_data=True,
    )
