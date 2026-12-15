"""Core types and polynomial utilities for the classical SIPG solvers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Union

import numpy as np
from numpy.polynomial.legendre import Legendre, leggauss, legval


Number = Union[int, float, np.number]
BoundaryKind = Literal["dirichlet", "neumann", "periodic"]


@dataclass(frozen=True)
class BoundaryCondition:
    """Boundary condition value may be a number or a callable.

    For 1D transient problems the callable signature is ``value(x, t)``.
    For 2D problems it is ``value(x, y)``.
    """

    kind: BoundaryKind
    value: Union[Number, Callable] = 0.0

    def __post_init__(self) -> None:
        if self.kind not in {"dirichlet", "neumann", "periodic"}:
            raise ValueError(f"Unsupported boundary condition: {self.kind}")


def call_coefficient(function_or_value, *args) -> np.ndarray:
    """Evaluate a scalar/callable coefficient and broadcast it to point shape."""

    shape = np.broadcast_arrays(*[np.asarray(arg) for arg in args])[0].shape
    if callable(function_or_value):
        value = function_or_value(*args)
    else:
        value = function_or_value
    return np.broadcast_to(np.asarray(value, dtype=float), shape)


def gauss_legendre_interval(order: int) -> tuple[np.ndarray, np.ndarray]:
    if order < 1:
        raise ValueError("Quadrature order must be positive")
    points, weights = leggauss(order)
    return points, weights


def gauss_triangle(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Tensor-product Duffy quadrature on the reference triangle.

    The reference triangle is ``(0,0), (1,0), (0,1)``.  Returned weights
    integrate over that triangle and therefore sum to 1/2.
    """

    q = max(2, int(order))
    z, w = leggauss(q)
    a = 0.5 * (z + 1.0)
    wa = 0.5 * w
    points = []
    weights = []
    for i, ai in enumerate(a):
        for j, bj in enumerate(a):
            points.append((ai, (1.0 - ai) * bj))
            weights.append(wa[i] * wa[j] * (1.0 - ai))
    return np.asarray(points), np.asarray(weights)


def legendre_basis_1d(degree: int, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values and reference derivatives of P_0, ..., P_degree."""

    xi = np.asarray(xi, dtype=float)
    values = np.empty((xi.size, degree + 1), dtype=float)
    derivatives = np.empty_like(values)
    for k in range(degree + 1):
        coefficients = np.zeros(k + 1)
        coefficients[-1] = 1.0
        values[:, k] = legval(xi, coefficients)
        derivatives[:, k] = Legendre(coefficients).deriv()(xi)
    return values, derivatives


def monomial_powers_2d(degree: int) -> list[tuple[int, int]]:
    return [(i, total - i) for total in range(degree + 1) for i in range(total + 1)]


def monomial_basis_2d(
    powers: list[tuple[int, int]], points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reference-triangle monomials and gradients.

    Returns values with shape ``(n_points, n_basis)`` and gradients with shape
    ``(n_points, n_basis, 2)``.
    """

    points = np.asarray(points, dtype=float)
    x = points[:, 0]
    y = points[:, 1]
    values = np.empty((len(points), len(powers)), dtype=float)
    gradients = np.empty((len(points), len(powers), 2), dtype=float)
    for column, (i, j) in enumerate(powers):
        values[:, column] = x**i * y**j
        gradients[:, column, 0] = i * x ** (i - 1) * y**j if i else 0.0
        gradients[:, column, 1] = j * x**i * y ** (j - 1) if j else 0.0
    return values, gradients
