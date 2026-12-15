"""Configurable 2D elliptic weak-form DGNN equation on triangular meshes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch

from classical_dg.core import gauss_triangle, monomial_basis_2d, monomial_powers_2d
from classical_dg.mesh import TriangularMesh
from classical_dg.star_problem import star_boundary_factors

from .base import Equation, LossReport
from .registry import register_equation


LOCAL_EDGES = ((0, 1), (1, 2), (2, 0))


@dataclass
class Poisson2DConfig:
    subdivisions_x: int = 8
    subdivisions_y: int | None = None
    volume_quadrature_order: int = 5
    edge_quadrature_points: int = 6
    test_degree: int = 2
    interface_condition: str = "state_gradient"
    coordinate_system: str = "physical"
    equation_weight: float = 1.0
    boundary_weight: float = 1.0
    interface_weight: float = 1.0
    max_element_area: float = 0.01
    # Reduce the test axis only. The element axis is always averaged.
    loss_reduction: str = field(default="sum", kw_only=True)


class Poisson2DWeakEquation(Equation):
    """Weak residual for ``-div(k grad u) + c u = f`` in two dimensions."""

    name = "poisson2d"
    input_dim = 2
    # Earlier checkpoints predate the configurable test reduction.
    legacy_loss_reduction = "mean"

    def __init__(
        self,
        config: Poisson2DConfig,
        source: Callable,
        mesh: TriangularMesh | None = None,
        diffusion: Callable | float = 1.0,
        reaction: Callable | float = 0.0,
        boundary_value: Callable | float = 0.0,
        exact: Optional[Callable] = None,
        static_data: bool = False,
    ) -> None:
        super().__init__()
        if config.loss_reduction not in {"sum", "mean"}:
            raise ValueError("loss_reduction must be 'sum' or 'mean'")
        if config.test_degree < 0:
            raise ValueError("test_degree must be non-negative")
        if config.interface_condition not in {"state", "state_gradient"}:
            raise ValueError(
                "interface_condition must be 'state' or 'state_gradient'"
            )
        if config.coordinate_system not in {"physical", "local_reference"}:
            raise ValueError(
                "coordinate_system must be 'physical' or 'local_reference'"
            )
        self.config = config
        self.triangular_mesh = mesh or TriangularMesh.unit_square(
            config.subdivisions_x, config.subdivisions_y
        )
        self.source = source
        self.diffusion = diffusion
        self.reaction = reaction
        self.boundary_value = boundary_value
        self.exact = exact
        self.static_data = static_data
        self.num_modules = self.triangular_mesh.n_elements

    def _coefficient(self, function_or_value, x, y):
        value = function_or_value(x, y) if callable(function_or_value) else function_or_value
        return torch.as_tensor(value, dtype=self.dtype, device=self.device).expand_as(x)

    def _prepare(self) -> None:
        self._prepare_mesh()
        # Only the bundled, fixed manufactured data opt in. Custom coefficients
        # may be trainable or change between calls to loss().
        self._fixed_fields = self._fields(self.mesh) if self.static_data else None
        self._fixed_boundary = None
        if self.static_data and self.boundary_element.numel():
            edges = self.mesh[..., self.n_volume :, :].unflatten(
                -2, (3, self.n_edge)
            )
            self._fixed_boundary = self._boundary_target(edges[..., 0], edges[..., 1])

    def _fields(self, coordinates):
        x, y = coordinates.unbind(dim=-1)
        return (
            self._coefficient(self.diffusion, x, y),
            self._coefficient(self.reaction, x, y),
            self._coefficient(self.source, x[:, : self.n_volume], y[:, : self.n_volume]),
            self.exact(x, y) if self.exact is not None else None,
        )

    def _prepare_mesh(self) -> None:
        cfg = self.config
        reference_volume, volume_weights = gauss_triangle(cfg.volume_quadrature_order)
        edge_nodes, edge_weights = np.polynomial.legendre.leggauss(cfg.edge_quadrature_points)
        edge_parameter = 0.5 * (edge_nodes + 1.0)
        reference_edges = (
            np.column_stack((edge_parameter, np.zeros_like(edge_parameter))),
            np.column_stack((1.0 - edge_parameter, edge_parameter)),
            np.column_stack((np.zeros_like(edge_parameter), 1.0 - edge_parameter)),
        )
        reference_all = np.concatenate((reference_volume, *reference_edges))
        powers = monomial_powers_2d(cfg.test_degree)
        basis_all, gradient_all = monomial_basis_2d(powers, reference_all)
        n_volume = len(reference_volume)
        self.n_volume = n_volume
        self.n_edge = len(edge_nodes)
        self.test_volume = torch.as_tensor(
            basis_all[:n_volume].T, dtype=self.dtype, device=self.device
        )
        self.test_edges = torch.as_tensor(
            basis_all[n_volume:].T.reshape(len(powers), 3, self.n_edge),
            dtype=self.dtype,
            device=self.device,
        )

        physical_all, physical_volume_weights = [], []
        physical_edge_weights, normals, physical_gradients = [], [], []
        origins, inverses = [], []
        for triangle in self.triangular_mesh.elements:
            vertices = self.triangular_mesh.points[triangle]
            matrix = np.column_stack((vertices[1] - vertices[0], vertices[2] - vertices[0]))
            inverse = np.linalg.inv(matrix)
            determinant = np.linalg.det(matrix)
            physical_all.append(reference_all @ matrix.T + vertices[0])
            origins.append(vertices[0])
            inverses.append(inverse)
            physical_volume_weights.append(determinant * volume_weights)
            physical_gradients.append(
                np.einsum("qbi,ij->qbj", gradient_all[:n_volume], inverse)
            )
            element_normals, element_edge_weights = [], []
            for a, b in LOCAL_EDGES:
                edge = vertices[b] - vertices[a]
                length = np.linalg.norm(edge)
                element_normals.append((edge[1], -edge[0]) / length)
                element_edge_weights.append(0.5 * length * edge_weights)
            normals.append(element_normals)
            physical_edge_weights.append(element_edge_weights)

        self.mesh = torch.as_tensor(np.asarray(physical_all), dtype=self.dtype, device=self.device)
        self.element_origins = torch.as_tensor(
            np.asarray(origins), dtype=self.dtype, device=self.device
        )
        self.element_inverses = torch.as_tensor(
            np.asarray(inverses), dtype=self.dtype, device=self.device
        )
        self.volume_weights = torch.as_tensor(
            np.asarray(physical_volume_weights), dtype=self.dtype, device=self.device
        )
        self.edge_weights = torch.as_tensor(
            np.asarray(physical_edge_weights), dtype=self.dtype, device=self.device
        )
        self.normals = torch.as_tensor(np.asarray(normals), dtype=self.dtype, device=self.device)
        self.test_gradient_volume = torch.as_tensor(
            np.asarray(physical_gradients).transpose(2, 0, 1, 3),
            dtype=self.dtype,
            device=self.device,
        )

        interior_pairs, boundary_entries = [], []
        for entries in self.triangular_mesh.edge_adjacency().values():
            if len(entries) == 2:
                interior_pairs.append((entries[0], entries[1]))
            else:
                boundary_entries.append(entries[0])
        self.interior_pairs = interior_pairs
        self.boundary_entries = boundary_entries
        # Keep the topology as device-side index tensors.  Building the DG
        # interface form one edge at a time creates thousands of tiny CUDA
        # kernels and an equally fragmented autograd graph.  Batched advanced
        # indexing preserves the exact per-edge reductions while launching a
        # constant number of kernels.
        if interior_pairs:
            interior_index = torch.as_tensor(
                interior_pairs, dtype=torch.long, device=self.device
            )
            self.interior_left_element = interior_index[:, 0, 0]
            self.interior_left_edge = interior_index[:, 0, 1]
            self.interior_right_element = interior_index[:, 1, 0]
            self.interior_right_edge = interior_index[:, 1, 1]
        else:
            empty = torch.empty(0, dtype=torch.long, device=self.device)
            self.interior_left_element = empty
            self.interior_left_edge = empty
            self.interior_right_element = empty
            self.interior_right_edge = empty
        if boundary_entries:
            boundary_index = torch.as_tensor(
                boundary_entries, dtype=torch.long, device=self.device
            )
            self.boundary_element = boundary_index[:, 0]
            self.boundary_edge = boundary_index[:, 1]
        else:
            self.boundary_element = torch.empty(
                0, dtype=torch.long, device=self.device
            )
            self.boundary_edge = torch.empty(
                0, dtype=torch.long, device=self.device
            )

    def model_input(self, physical_coordinates):
        if self.config.coordinate_system == "physical":
            return physical_coordinates
        singleton_shape = (self.num_modules,) + (1,) * (
            physical_coordinates.ndim - 2
        ) + (2,)
        origins = self.element_origins.reshape(singleton_shape)
        spatial = physical_coordinates[..., :2] - origins
        reference = torch.einsum(
            "e...i,eji->e...j", spatial, self.element_inverses
        )
        if physical_coordinates.shape[-1] == 2:
            return reference
        return torch.cat((reference, physical_coordinates[..., 2:]), dim=-1)

    def _boundary_target(self, x_edges, y_edges):
        indices = (self.boundary_element, ..., self.boundary_edge, slice(None))
        return self._coefficient(self.boundary_value, x_edges[indices], y_edges[indices])

    def _edge_losses(self, u_edges, flux_edges, x_edges, y_edges):
        """Gather both traces once per face, with an optional time axis."""

        if self.interior_left_element.numel():
            left = (self.interior_left_element, ..., self.interior_left_edge, slice(None))
            right = (self.interior_right_element, ..., self.interior_right_edge, slice(None))
            jump = u_edges[left] - u_edges[right].flip(-1)
            interface_terms = jump.square().mean(dim=tuple(range(1, jump.ndim)))
            if self.config.interface_condition == "state_gradient":
                components = (slice(None),)
                flux_jump = flux_edges[left + components] - flux_edges[right + components].flip(-2)
                interface_terms = interface_terms + flux_jump.square().mean(
                    dim=tuple(range(1, flux_jump.ndim))
                )
            interface_loss = interface_terms.mean()
        else:
            interface_loss = torch.zeros(
                (), dtype=self.dtype, device=self.device
            )

        if self.boundary_element.numel():
            boundary_u = u_edges[self.boundary_element, ..., self.boundary_edge, :]
            target = self._fixed_boundary
            if target is None:
                target = self._boundary_target(x_edges, y_edges)
            boundary_loss = (boundary_u - target).square().mean(
                dim=tuple(range(1, boundary_u.ndim))
            ).mean()
        else:
            boundary_loss = torch.zeros(
                (), dtype=self.dtype, device=self.device
            )
        return interface_loss, boundary_loss

    def weak_residual(self, prediction, flux, reaction, source):
        """Return one signed moment per test function and element."""
        u_volume = prediction[:, : self.n_volume]
        flux_volume = flux[:, : self.n_volume]
        volume_residual = torch.sum(
            (
                torch.sum(flux_volume[None] * self.test_gradient_volume, dim=-1)
                + reaction[None, :, : self.n_volume] * u_volume[None] * self.test_volume[:, None]
                - source[None] * self.test_volume[:, None]
            )
            * self.volume_weights[None],
            dim=-1,
        )

        flux_edges = flux[:, self.n_volume :].reshape(self.num_modules, 3, self.n_edge, 2)
        normal_flux = torch.sum(flux_edges * self.normals[:, :, None], dim=-1)
        boundary_form = torch.sum(
            normal_flux[None] * self.test_edges[:, None] * self.edge_weights[None],
            dim=(-1, -2),
        )
        return volume_residual - boundary_form

    def reduce_weak_residual(self, residual: torch.Tensor) -> torch.Tensor:
        """Reduce [test, element, ...] moments without diluting low-order tests."""
        squared = residual.square()
        if self.config.loss_reduction == "sum":
            return squared.sum(dim=0).mean()
        return squared.mean()

    def loss(self, model) -> LossReport:
        coordinates = self.mesh.detach().clone().requires_grad_(True)
        prediction = model(self.model_input(coordinates))[..., 0]
        gradient = torch.autograd.grad(
            prediction, coordinates, torch.ones_like(prediction), create_graph=True
        )[0]
        x, y = coordinates[..., 0], coordinates[..., 1]
        diffusion, reaction, source, exact = self._fixed_fields or self._fields(coordinates)
        flux = diffusion[..., None] * gradient

        weak_residual = self.weak_residual(prediction, flux, reaction, source)
        equation_loss = self.reduce_weak_residual(weak_residual)

        u_edges = prediction[:, self.n_volume :].reshape(self.num_modules, 3, self.n_edge)
        flux_edges = flux[:, self.n_volume :].reshape(self.num_modules, 3, self.n_edge, 2)
        x_edges = x[:, self.n_volume :].reshape(self.num_modules, 3, self.n_edge)
        y_edges = y[:, self.n_volume :].reshape(self.num_modules, 3, self.n_edge)
        interface_loss, boundary_loss = self._edge_losses(
            u_edges, flux_edges, x_edges, y_edges
        )
        cfg = self.config
        total = (
            cfg.equation_weight * equation_loss
            + cfg.interface_weight * interface_loss
            + cfg.boundary_weight * boundary_loss
        )
        metrics = {
            "conservation_rms": torch.sqrt(torch.mean(weak_residual[0].square())),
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
            {"equation": equation_loss, "interface": interface_loss, "boundary": boundary_loss},
            metrics,
        )


@register_equation("poisson2d")
def manufactured_poisson2d(**kwargs) -> Poisson2DWeakEquation:
    config = Poisson2DConfig(**kwargs)
    exact = lambda x, y: torch.sin(torch.pi * x) * torch.sin(torch.pi * y)
    return Poisson2DWeakEquation(
        config,
        source=lambda x, y: 2.0 * torch.pi**2 * exact(x, y),
        exact=exact,
        static_data=True,
    )


@register_equation("poisson2d_lshape")
def manufactured_poisson2d_lshape(**kwargs) -> Poisson2DWeakEquation:
    """Smooth manufactured problem on an L-shaped non-convex domain.

    The polynomial solution vanishes on both the exterior boundary and the
    two edges meeting at the re-entrant corner.  Unlike the legacy constant
    source example, this gives an independent error oracle for optimization
    and performance comparisons.
    """

    config = Poisson2DConfig(**kwargs)
    if config.subdivisions_y not in (None, config.subdivisions_x):
        raise ValueError("poisson2d_lshape requires equal x/y subdivisions")
    mesh = TriangularMesh.l_shape(config.subdivisions_x)

    def factor(value):
        return value * (1.0 - value) * (value - 0.5)

    def exact(x, y):
        # Keep the manufactured field O(1).  The unscaled polynomial peaks at
        # only about 2e-3, which makes absolute loss tolerances misleading and
        # leaves random initial predictions much larger than the solution.
        return 64.0 * factor(x) * factor(y)

    def source(x, y):
        return 64.0 * (
            (6.0 * x - 3.0) * factor(y)
            + (6.0 * y - 3.0) * factor(x)
        )

    equation = Poisson2DWeakEquation(
        config,
        source=source,
        mesh=mesh,
        boundary_value=0.0,
        exact=exact,
        static_data=True,
    )
    equation.name = "poisson2d_lshape"
    return equation


@register_equation("poisson2d_star")
def manufactured_poisson2d_star(**kwargs) -> Poisson2DWeakEquation:
    """Smooth manufactured Poisson problem on a five-point-star domain."""

    config = Poisson2DConfig(**kwargs)
    mesh = TriangularMesh.five_point_star(config.max_element_area)
    a_np, b_np, c_np, scale = star_boundary_factors()

    def factors(x, y):
        a = torch.as_tensor(a_np, dtype=x.dtype, device=x.device)
        b = torch.as_tensor(b_np, dtype=x.dtype, device=x.device)
        c = torch.as_tensor(c_np, dtype=x.dtype, device=x.device)
        return x[..., None] * a + y[..., None] * b + c, a, b

    def exact(x, y):
        values, _, _ = factors(x, y)
        return scale * torch.prod(values, dim=-1)

    def source(x, y):
        values, a, b = factors(x, y)
        laplacian = torch.zeros_like(x)
        for first in range(10):
            for second in range(first + 1, 10):
                keep = [
                    index
                    for index in range(10)
                    if index not in (first, second)
                ]
                remaining = torch.prod(values[..., keep], dim=-1)
                laplacian = laplacian + 2.0 * (
                    a[first] * a[second] + b[first] * b[second]
                ) * remaining
        return -scale * laplacian

    equation = Poisson2DWeakEquation(
        config,
        source=source,
        mesh=mesh,
        boundary_value=0.0,
        exact=exact,
        static_data=True,
    )
    equation.name = "poisson2d_star"
    return equation


@register_equation("poisson2d_star_constant")
def constant_source_poisson2d_star(**kwargs) -> Poisson2DWeakEquation:
    """The legacy five-point-star problem ``-Delta u=10``, ``u=0``."""

    config = Poisson2DConfig(**kwargs)
    equation = Poisson2DWeakEquation(
        config,
        source=lambda x, y: torch.full_like(x, 10.0),
        mesh=TriangularMesh.five_point_star(config.max_element_area),
        boundary_value=0.0,
        exact=None,
        static_data=True,
    )
    equation.name = "poisson2d_star_constant"
    return equation
