"""Geometry and manufactured data for the five-point-star Poisson problem."""

from __future__ import annotations

import math

import numpy as np


def star_vertices() -> np.ndarray:
    """Return the ten counter-clockwise vertices of the legacy pentangle."""

    outer = 1.0
    inner = outer / (
        math.sin(math.pi / 5.0) * math.tan(2.0 * math.pi / 5.0)
        + math.cos(math.pi / 5.0)
    )
    vertices = []
    for index in range(10):
        angle = math.pi / 2.0 + index * math.pi / 5.0
        radius = outer if index % 2 == 0 else inner
        vertices.append((radius * math.cos(angle), radius * math.sin(angle)))
    return np.asarray(vertices, dtype=float)


def star_boundary_factors() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return normalized line factors and a scale giving ``u(0,0)=1``."""

    vertices = star_vertices()
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    a = -edges[:, 1] / lengths
    b = edges[:, 0] / lengths
    c = -(a * vertices[:, 0] + b * vertices[:, 1])
    scale = 1.0 / float(np.prod(c))
    return a, b, c, scale


_A, _B, _C, _SCALE = star_boundary_factors()


def star_exact(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    factors = x[..., None] * _A + y[..., None] * _B + _C
    return _SCALE * np.prod(factors, axis=-1)


def star_exact_gradient(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    factors = x[..., None] * _A + y[..., None] * _B + _C
    gradient_x = np.zeros_like(x, dtype=float)
    gradient_y = np.zeros_like(y, dtype=float)
    for index in range(10):
        remaining = np.prod(np.delete(factors, index, axis=-1), axis=-1)
        gradient_x += _A[index] * remaining
        gradient_y += _B[index] * remaining
    return _SCALE * np.stack((gradient_x, gradient_y), axis=-1)


def star_source(x, y):
    """Return ``-Delta u`` without divisions by vanishing boundary factors."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    factors = x[..., None] * _A + y[..., None] * _B + _C
    laplacian = np.zeros_like(x, dtype=float)
    for first in range(10):
        for second in range(first + 1, 10):
            remaining = np.prod(
                np.delete(factors, (first, second), axis=-1), axis=-1
            )
            laplacian += 2.0 * (
                _A[first] * _A[second] + _B[first] * _B[second]
            ) * remaining
    return -_SCALE * laplacian
