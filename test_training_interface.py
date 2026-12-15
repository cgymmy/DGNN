"""Fast interface tests for the equation-independent neural training stack."""

from __future__ import annotations

import unittest
from collections import OrderedDict

import torch

from src.equations import (
    ConservationLaw1DConfig,
    ConservationLaw1DWeakEquation,
    Poisson1DConfig,
    Poisson1DWeakEquation,
    available_equations,
    create_equation,
)
from src.nn import ModelConfig, ParallelLinear, build_model


class TestTrainingInterface(unittest.TestCase):
    def _backward_is_finite(self, equation):
        equation.prepare(torch.device("cpu"), torch.float64)
        model = build_model(
            equation, ModelConfig(hidden_size=6, num_layers=2, activation="tanh")
        ).to(dtype=torch.float64)
        report = equation.loss(model)
        self.assertTrue(torch.isfinite(report.total))
        report.total.backward()
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()))

    def test_registry(self):
        self.assertEqual(
            available_equations(),
            ("burgers1d", "heat2d", "poisson1d", "poisson2d", "poisson2d_lshape", "poisson2d_star", "poisson2d_star_constant"),
        )
        self.assertEqual(create_equation("poisson1d", n_elements=2).num_modules, 2)

    def test_custom_poisson_coefficients(self):
        equation = Poisson1DWeakEquation(
            Poisson1DConfig(n_elements=3, quadrature_points=4, test_degree=2),
            diffusion=lambda x: 1.0 + x,
            reaction=0.25,
            source=lambda x: torch.sin(x),
            left_boundary=0.0,
            right_boundary=1.0,
        )
        self._backward_is_finite(equation)

    def test_conservation_law(self):
        equation = ConservationLaw1DWeakEquation(
            ConservationLaw1DConfig(
                n_elements=3, time_points=4, quadrature_points=4, test_degree=2
            ),
            flux=lambda u: 0.5 * u.square(),
            initial=lambda x: torch.sin(x),
        )
        self._backward_is_finite(equation)

    def test_burgers_sum_reduction_matches_legacy_scaling(self):
        common = dict(
            n_elements=3,
            time_points=4,
            quadrature_points=5,
            test_degree=2,
            test_basis="monomial",
            interface_condition="state",
            periodic_condition="state_derivative",
        )
        summed = create_equation(
            "burgers1d", **common, loss_reduction="sum"
        ).prepare(torch.device("cpu"), torch.float64)
        averaged = create_equation(
            "burgers1d", **common, loss_reduction="mean"
        ).prepare(torch.device("cpu"), torch.float64)
        torch.manual_seed(31)
        model = build_model(summed, ModelConfig(hidden_size=5, num_layers=2)).to(
            dtype=torch.float64
        )
        sum_report = summed.loss(model)
        mean_report = averaged.loss(model)
        counts = {
            "equation": 3 * 3 * 4,
            "initial": 3 * 7,
            "interface": 2 * 4,
            "periodic": 4,
        }
        for term, count in counts.items():
            self.assertTrue(
                torch.allclose(
                    sum_report.terms[term], count * mean_report.terms[term]
                )
            )

    def test_burgers_legendre_values_and_derivatives(self):
        equation = create_equation(
            "burgers1d",
            n_elements=2,
            time_points=3,
            quadrature_points=6,
            test_degree=3,
            test_basis="legendre",
        ).prepare(torch.device("cpu"), torch.float64)
        centers = torch.tensor([torch.pi / 2, 3 * torch.pi / 2], dtype=torch.float64)
        sizes = torch.full((2,), torch.pi, dtype=torch.float64)
        xi = 2.0 * (equation.xmesh - centers[:, None]) / sizes[:, None]
        expected = torch.stack(
            (
                torch.ones_like(xi),
                xi,
                0.5 * (3.0 * xi.square() - 1.0),
                0.5 * (5.0 * xi**3 - 3.0 * xi),
            )
        )
        reference_derivatives = torch.stack(
            (
                torch.zeros_like(xi),
                torch.ones_like(xi),
                3.0 * xi,
                0.5 * (15.0 * xi.square() - 3.0),
            )
        )
        self.assertTrue(torch.allclose(equation.test_values, expected))
        self.assertTrue(
            torch.allclose(
                equation.test_derivatives,
                reference_derivatives * 2.0 / sizes[None, :, None],
            )
        )

    def test_burgers_state_gradient_interface_adds_gradient_jump(self):
        state = create_equation(
            "burgers1d",
            n_elements=3,
            time_points=4,
            quadrature_points=5,
            interface_condition="state",
        ).prepare(torch.device("cpu"), torch.float64)
        state_gradient = create_equation(
            "burgers1d",
            n_elements=3,
            time_points=4,
            quadrature_points=5,
            interface_condition="state_gradient",
        ).prepare(torch.device("cpu"), torch.float64)
        torch.manual_seed(19)
        model = build_model(state, ModelConfig(hidden_size=5, num_layers=2)).to(
            dtype=torch.float64
        )
        state_loss = state.loss(model).terms["interface"]
        state_gradient_loss = state_gradient.loss(model).terms["interface"]
        self.assertGreaterEqual(float(state_gradient_loss), float(state_loss))

    def test_poisson2d(self):
        equation = create_equation(
            "poisson2d",
            subdivisions_x=2,
            subdivisions_y=2,
            volume_quadrature_order=3,
            edge_quadrature_points=3,
            test_degree=1,
        )
        self._backward_is_finite(equation)

    def test_five_point_star_mesh_and_manufactured_problem(self):
        equation = create_equation(
            "poisson2d_star",
            max_element_area=0.04,
            volume_quadrature_order=8,
            edge_quadrature_points=8,
            test_degree=2,
            interface_condition="state_gradient",
        ).prepare(torch.device("cpu"), torch.float64)
        self.assertGreater(equation.num_modules, 20)
        boundary = equation.mesh[:, equation.n_volume :].reshape(
            equation.num_modules, 3, equation.n_edge, 2
        )[
            equation.boundary_element, equation.boundary_edge
        ]
        values = equation.exact(boundary[..., 0], boundary[..., 1])
        self.assertLess(float(values.abs().max()), 1e-12)

        class ExactStar(torch.nn.Module):
            def forward(self, coordinates):
                return equation.exact(
                    coordinates[..., 0], coordinates[..., 1]
                )[..., None]

        report = equation.loss(ExactStar())
        self.assertLess(float(report.terms["equation"]), 1e-18)
        self.assertLess(float(report.terms["boundary"]), 1e-20)
        self.assertLess(float(report.terms["interface"]), 1e-20)

    def test_heat2d_corrected_weak_form(self):
        equation = create_equation(
            "heat2d",
            subdivisions_x=2,
            subdivisions_y=2,
            time_points=3,
            volume_quadrature_order=3,
            edge_quadrature_points=3,
            test_degree=1,
        )
        self._backward_is_finite(equation)
        prepared = equation.prepare(torch.device("cpu"), torch.float64)
        self.assertEqual(prepared.mesh.shape[-1], 3)
        x = torch.tensor([0.23], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([0.41], dtype=torch.float64, requires_grad=True)
        t = torch.tensor([0.37], dtype=torch.float64, requires_grad=True)
        exact = prepared.space_time_exact(x, y, t)
        derivatives = torch.autograd.grad(
            exact, (x, y, t), torch.ones_like(exact), create_graph=True
        )
        u_xx = torch.autograd.grad(
            derivatives[0], x, torch.ones_like(x), create_graph=True
        )[0]
        u_yy = torch.autograd.grad(
            derivatives[1], y, torch.ones_like(y), create_graph=True
        )[0]
        source = prepared.space_time_source(x, y, t)
        self.assertTrue(torch.allclose(derivatives[2] - u_xx - u_yy, source))

    def test_manufactured_solutions_satisfy_complete_weak_losses(self):
        class ExactPoisson(torch.nn.Module):
            def forward(self, coordinates):
                x = coordinates[..., 0]
                return (x * torch.cos(15.0 * torch.pi * x))[..., None]

        poisson = create_equation(
            "poisson1d",
            n_elements=8,
            quadrature_points=40,
            test_degree=5,
            test_basis="legendre",
            loss_reduction="mean",
            interface_condition="state_flux",
        ).prepare(torch.device("cpu"), torch.float64)
        poisson_report = poisson.loss(ExactPoisson())
        self.assertLess(float(poisson_report.terms["equation"]), 1e-20)
        self.assertLess(float(poisson_report.terms["boundary"]), 1e-20)
        self.assertLess(float(poisson_report.terms["interface"]), 1e-20)

        class ExactHeat(torch.nn.Module):
            def forward(self, coordinates):
                x, y, t = (
                    coordinates[..., 0],
                    coordinates[..., 1],
                    coordinates[..., 2],
                )
                value = (
                    torch.sin(2.0 * torch.pi * x)
                    * torch.sin(2.0 * torch.pi * y)
                    * torch.cos(torch.pi * t)
                )
                return value[..., None]

        heat = create_equation(
            "heat2d",
            subdivisions_x=3,
            subdivisions_y=3,
            time_points=5,
            volume_quadrature_order=10,
            edge_quadrature_points=12,
            test_degree=2,
            interface_condition="state_gradient",
        ).prepare(torch.device("cpu"), torch.float64)
        heat_report = heat.loss(ExactHeat())
        self.assertLess(float(heat_report.terms["equation"]), 1e-14)
        self.assertLess(float(heat_report.terms["initial"]), 1e-20)
        self.assertLess(float(heat_report.terms["boundary"]), 1e-20)
        self.assertLess(float(heat_report.terms["interface"]), 1e-20)

    def test_poisson_interface_modes_are_backward_compatible(self):
        torch.manual_seed(23)
        state = create_equation(
            "poisson1d", n_elements=3, quadrature_points=5,
            interface_condition="state"
        ).prepare(torch.device("cpu"), torch.float64)
        state_flux = create_equation(
            "poisson1d", n_elements=3, quadrature_points=5,
            interface_condition="state_flux"
        ).prepare(torch.device("cpu"), torch.float64)
        model = build_model(state, ModelConfig(hidden_size=5, num_layers=2)).to(
            dtype=torch.float64
        )
        state_value = state.loss(model).terms["interface"]
        flux_value = state_flux.loss(model).terms["interface"]
        self.assertGreaterEqual(float(flux_value), float(state_value))

        state_2d = create_equation(
            "poisson2d", subdivisions_x=2, subdivisions_y=2,
            volume_quadrature_order=3, edge_quadrature_points=3,
            test_degree=1, interface_condition="state"
        ).prepare(torch.device("cpu"), torch.float64)
        state_gradient_2d = create_equation(
            "poisson2d", subdivisions_x=2, subdivisions_y=2,
            volume_quadrature_order=3, edge_quadrature_points=3,
            test_degree=1, interface_condition="state_gradient"
        ).prepare(torch.device("cpu"), torch.float64)
        torch.manual_seed(29)
        model_2d = build_model(
            state_2d, ModelConfig(hidden_size=5, num_layers=2)
        ).to(dtype=torch.float64)
        state_value_2d = state_2d.loss(model_2d).terms["interface"]
        gradient_value_2d = state_gradient_2d.loss(model_2d).terms["interface"]
        self.assertGreaterEqual(float(gradient_value_2d), float(state_value_2d))

    def test_lshape_mesh_and_manufactured_problem(self):
        equation = create_equation(
            "poisson2d_lshape",
            subdivisions_x=4,
            subdivisions_y=4,
            volume_quadrature_order=3,
            edge_quadrature_points=3,
            test_degree=1,
        )
        mesh = equation.triangular_mesh
        self.assertEqual(mesh.n_elements, 24)
        vertices = mesh.points[mesh.elements]
        twice_areas = abs(
            torch.as_tensor(
                [
                    (b[0] - a[0]) * (c[1] - a[1])
                    - (b[1] - a[1]) * (c[0] - a[0])
                    for a, b, c in vertices
                ]
            )
        )
        self.assertAlmostEqual(float(0.5 * twice_areas.sum()), 0.75)
        centroids = vertices.mean(axis=1)
        self.assertFalse(((centroids[:, 0] > 0.5) & (centroids[:, 1] > 0.5)).any())
        self._backward_is_finite(equation)

    def test_lshape_local_reference_coordinates(self):
        equation = create_equation(
            "poisson2d_lshape",
            subdivisions_x=4,
            subdivisions_y=4,
            volume_quadrature_order=3,
            edge_quadrature_points=3,
            test_degree=1,
            coordinate_system="local_reference",
        ).prepare(torch.device("cpu"), torch.float64)
        reference = equation.model_input(equation.mesh)
        self.assertGreaterEqual(float(reference.min()), -1e-12)
        self.assertLessEqual(float(reference.max()), 1.0 + 1e-12)
        self._backward_is_finite(equation)

    def test_poisson2d_batched_edges_match_loop_formula(self):
        equation = create_equation(
            "poisson2d",
            subdivisions_x=2,
            subdivisions_y=2,
            volume_quadrature_order=3,
            edge_quadrature_points=4,
            test_degree=1,
        ).prepare(torch.device("cpu"), torch.float64)
        torch.manual_seed(17)
        u_edges = torch.randn(
            equation.num_modules,
            3,
            equation.n_edge,
            dtype=torch.float64,
            requires_grad=True,
        )
        flux_edges = torch.randn(
            equation.num_modules,
            3,
            equation.n_edge,
            2,
            dtype=torch.float64,
            requires_grad=True,
        )
        x_edges = equation.mesh[:, equation.n_volume :, 0].reshape(
            equation.num_modules, 3, equation.n_edge
        )
        y_edges = equation.mesh[:, equation.n_volume :, 1].reshape(
            equation.num_modules, 3, equation.n_edge
        )

        interface_terms = []
        for (left_element, left_edge), (right_element, right_edge) in equation.interior_pairs:
            interface_terms.append(
                torch.mean(
                    (
                        u_edges[left_element, left_edge]
                        - torch.flip(u_edges[right_element, right_edge], dims=(0,))
                    ).square()
                )
                + torch.mean(
                    (
                        flux_edges[left_element, left_edge]
                        - torch.flip(flux_edges[right_element, right_edge], dims=(0,))
                    ).square()
                )
            )
        expected_interface = torch.stack(interface_terms).mean()
        boundary_terms = []
        for element, edge in equation.boundary_entries:
            target = equation._coefficient(
                equation.boundary_value,
                x_edges[element, edge],
                y_edges[element, edge],
            )
            boundary_terms.append(
                torch.mean((u_edges[element, edge] - target).square())
            )
        expected_boundary = torch.stack(boundary_terms).mean()
        expected = expected_interface + expected_boundary

        actual_interface, actual_boundary = equation._edge_losses(
            u_edges, flux_edges, x_edges, y_edges
        )
        actual = actual_interface + actual_boundary
        self.assertTrue(torch.equal(actual_interface, expected_interface))
        self.assertTrue(torch.equal(actual_boundary, expected_boundary))
        expected_gradients = torch.autograd.grad(
            expected, (u_edges, flux_edges), retain_graph=True
        )
        actual_gradients = torch.autograd.grad(actual, (u_edges, flux_edges))
        for actual_gradient, expected_gradient in zip(
            actual_gradients, expected_gradients
        ):
            self.assertTrue(torch.equal(actual_gradient, expected_gradient))

    def test_data_parallel_axis_is_rejected(self):
        layer = ParallelLinear(num_modules=3, in_features=1, out_features=2)
        with self.assertRaisesRegex(ValueError, "Do not use nn.DataParallel"):
            layer(torch.zeros(2, 5, 1))

    def test_parallel_linear_reproduces_legacy_initialization(self):
        torch.manual_seed(1234)
        legacy_weight = torch.randn(3, 4, 2)
        legacy_bias = torch.randn(3, 4)
        torch.manual_seed(1234)
        layer = ParallelLinear(3, 2, 4, initialization="legacy_normal")
        self.assertTrue(torch.equal(layer.weight, legacy_weight))
        self.assertTrue(torch.equal(layer.bias, legacy_bias))
        inputs = torch.randn(3, 5, 2)
        expected = torch.einsum("noi,nli->nlo", legacy_weight, inputs)
        expected = expected + legacy_bias.unsqueeze(1)
        self.assertTrue(torch.equal(layer(inputs), expected))


    def test_poisson_sum_reduction_matches_legacy_scaling(self):
        common = dict(n_elements=3, quadrature_points=4, test_degree=2)
        summed = Poisson1DWeakEquation(
            Poisson1DConfig(**common, loss_reduction="sum"),
            source=lambda x: torch.sin(x),
        ).prepare(torch.device("cpu"), torch.float64)
        averaged = Poisson1DWeakEquation(
            Poisson1DConfig(**common, loss_reduction="mean"),
            source=lambda x: torch.sin(x),
        ).prepare(torch.device("cpu"), torch.float64)
        torch.manual_seed(9)
        model = build_model(summed, ModelConfig(hidden_size=5, num_layers=2)).to(
            dtype=torch.float64
        )
        sum_report = summed.loss(model)
        mean_report = averaged.loss(model)
        self.assertTrue(
            torch.allclose(sum_report.terms["equation"], 9 * mean_report.terms["equation"])
        )
        self.assertTrue(
            torch.allclose(sum_report.terms["interface"], 2 * mean_report.terms["interface"])
        )
        self.assertTrue(
            torch.equal(sum_report.terms["boundary"], mean_report.terms["boundary"])
        )

    def test_poisson1d_legendre_values_and_derivatives(self):
        equation = Poisson1DWeakEquation(
            Poisson1DConfig(
                n_elements=2,
                quadrature_points=6,
                test_degree=3,
                test_basis="legendre",
            ),
            source=lambda x: torch.zeros_like(x),
        ).prepare(torch.device("cpu"), torch.float64)
        xi = (
            2.0
            * (equation.mesh[..., 0] - equation.centers[:, None])
            / equation.sizes[:, None]
        )
        expected_values = torch.stack(
            (
                torch.ones_like(xi),
                xi,
                0.5 * (3.0 * xi.square() - 1.0),
                0.5 * (5.0 * xi**3 - 3.0 * xi),
            )
        )
        expected_reference_derivatives = torch.stack(
            (
                torch.zeros_like(xi),
                torch.ones_like(xi),
                3.0 * xi,
                0.5 * (15.0 * xi.square() - 3.0),
            )
        )
        expected_derivatives = (
            expected_reference_derivatives
            * 2.0
            / equation.sizes[None, :, None]
        )
        self.assertTrue(torch.allclose(equation.test_values, expected_values))
        self.assertTrue(
            torch.allclose(equation.test_derivatives, expected_derivatives)
        )

    def test_poisson1d_orthonormal_legendre_gram_matrix(self):
        equation = Poisson1DWeakEquation(
            Poisson1DConfig(
                domain=(0.0, 1.5),
                n_elements=3,
                quadrature_points=8,
                test_degree=4,
                test_basis="legendre_orthonormal",
            ),
            source=lambda x: torch.zeros_like(x),
        ).prepare(torch.device("cpu"), torch.float64)
        interior_values = equation.test_values[:, :, 1:-1]
        gram = torch.einsum(
            "dei,fei,ei->edf",
            interior_values,
            interior_values,
            equation.weights,
        )
        identity = torch.eye(5, dtype=torch.float64).expand(3, 5, 5)
        self.assertTrue(
            torch.allclose(gram, identity, atol=1e-13, rtol=1e-13)
        )

    def test_poisson1d_all_test_bases_have_finite_gradients(self):
        for basis in ("monomial", "legendre", "legendre_orthonormal"):
            with self.subTest(basis=basis):
                equation = Poisson1DWeakEquation(
                    Poisson1DConfig(
                        n_elements=3,
                        quadrature_points=5,
                        test_degree=3,
                        test_basis=basis,
                    ),
                    source=lambda x: torch.sin(x),
                )
                self._backward_is_finite(equation)

    def test_legacy_dgnet_checkpoint_layout_is_converted(self):
        equation = create_equation("poisson1d", n_elements=2, quadrature_points=3)
        first = build_model(equation, ModelConfig(hidden_size=5, num_layers=2))
        transposed_layout = OrderedDict(
            (
                key,
                value.transpose(1, 2).contiguous()
                if key.endswith(".weight") and value.ndim == 3
                else value.clone(),
            )
            for key, value in first.state_dict().items()
        )
        second = build_model(equation, ModelConfig(hidden_size=5, num_layers=2))
        second.load_state_dict(transposed_layout)
        inputs = torch.randn(2, 4, 1)
        self.assertTrue(torch.allclose(first(inputs), second(inputs)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
