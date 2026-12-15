"""Small mesh objects used by the classical DG implementation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Mesh1D:
    nodes: np.ndarray

    def __post_init__(self) -> None:
        nodes = np.asarray(self.nodes, dtype=float)
        if nodes.ndim != 1 or len(nodes) < 2 or np.any(np.diff(nodes) <= 0):
            raise ValueError("Mesh1D nodes must be a strictly increasing 1D array")
        object.__setattr__(self, "nodes", nodes)

    @classmethod
    def uniform(cls, domain: tuple[float, float], n_elements: int) -> "Mesh1D":
        if n_elements < 1:
            raise ValueError("n_elements must be positive")
        return cls(np.linspace(domain[0], domain[1], n_elements + 1))

    @property
    def n_elements(self) -> int:
        return len(self.nodes) - 1

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self.nodes)


@dataclass(frozen=True)
class TriangularMesh:
    points: np.ndarray
    elements: np.ndarray

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=float)
        elements = np.asarray(self.elements, dtype=int).copy()
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must have shape (n_points, 2)")
        if elements.ndim != 2 or elements.shape[1] != 3:
            raise ValueError("elements must have shape (n_elements, 3)")
        if elements.size and (elements.min() < 0 or elements.max() >= len(points)):
            raise ValueError("element connectivity contains invalid point indices")
        for index, triangle in enumerate(elements):
            coordinates = points[triangle]
            signed_twice_area = np.cross(coordinates[1] - coordinates[0], coordinates[2] - coordinates[0])
            if abs(signed_twice_area) < 1e-14:
                raise ValueError(f"degenerate triangle at element {index}")
            if signed_twice_area < 0:
                elements[index, [1, 2]] = elements[index, [2, 1]]
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "elements", elements)

    @classmethod
    def unit_square(cls, nx: int, ny: int | None = None) -> "TriangularMesh":
        """Structured unit-square mesh, split into two triangles per cell."""

        ny = nx if ny is None else ny
        if nx < 1 or ny < 1:
            raise ValueError("nx and ny must be positive")
        xs = np.linspace(0.0, 1.0, nx + 1)
        ys = np.linspace(0.0, 1.0, ny + 1)
        points = np.asarray([(x, y) for y in ys for x in xs])

        def node(i: int, j: int) -> int:
            return j * (nx + 1) + i

        elements = []
        for j in range(ny):
            for i in range(nx):
                lower_left = node(i, j)
                lower_right = node(i + 1, j)
                upper_left = node(i, j + 1)
                upper_right = node(i + 1, j + 1)
                elements.append((lower_left, lower_right, upper_right))
                elements.append((lower_left, upper_right, upper_left))
        return cls(points, np.asarray(elements, dtype=int))

    @classmethod
    def l_shape(cls, subdivisions: int) -> "TriangularMesh":
        """Structured mesh of ``(0,1)^2 \\ [1/2,1]^2``.

        An even subdivision count makes the re-entrant corner coincide with
        mesh lines.  Unused vertices in the removed upper-right quadrant are
        discarded so boundary topology remains unambiguous.
        """

        if subdivisions < 2 or subdivisions % 2:
            raise ValueError("L-shape subdivisions must be a positive even integer")
        full = cls.unit_square(subdivisions, subdivisions)
        vertices = full.points[full.elements]
        centroids = vertices.mean(axis=1)
        keep = ~((centroids[:, 0] > 0.5) & (centroids[:, 1] > 0.5))
        elements = full.elements[keep]
        used = np.unique(elements)
        remap = np.full(len(full.points), -1, dtype=int)
        remap[used] = np.arange(len(used))
        return cls(full.points[used], remap[elements])

    @classmethod
    def five_point_star(
        cls, max_element_area: float = 0.01, minimum_angle: float = 30.0
    ) -> "TriangularMesh":
        """Constrained Delaunay mesh of the legacy five-point-star domain."""

        if max_element_area <= 0:
            raise ValueError("max_element_area must be positive")
        if not 0 < minimum_angle < 34:
            raise ValueError("minimum_angle must lie between 0 and 34 degrees")
        try:
            from triangle import triangulate
        except ImportError as error:
            raise ImportError(
                "TriangularMesh.five_point_star requires the 'triangle' package"
            ) from error
        from .star_problem import star_vertices

        vertices = star_vertices()
        segments = np.asarray(
            [(index, (index + 1) % len(vertices)) for index in range(len(vertices))],
            dtype=int,
        )
        options = f"pq{minimum_angle:g}a{max_element_area:g}e"
        result = triangulate(
            {"vertices": vertices, "segments": segments}, options
        )
        if "triangles" not in result:
            raise RuntimeError("triangle did not produce a five-point-star mesh")
        return cls(result["vertices"], result["triangles"])

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    def edge_adjacency(self) -> dict[tuple[int, int], list[tuple[int, int]]]:
        local_edges = ((0, 1), (1, 2), (2, 0))
        adjacency: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for element_index, triangle in enumerate(self.elements):
            for local_edge, (a, b) in enumerate(local_edges):
                key = tuple(sorted((int(triangle[a]), int(triangle[b]))))
                adjacency.setdefault(key, []).append((element_index, local_edge))
        if any(len(entries) > 2 for entries in adjacency.values()):
            raise ValueError("non-manifold mesh: an edge belongs to more than two elements")
        return adjacency
