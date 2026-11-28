"""Unstructured mesh topology.

Structured meshes need no class: a :class:`~maggie.core.field.Field` carries
their edges as coords on its ``x``/``y``/``z`` (or ``r``/``theta``/``phi``)
axes. An unstructured mesh (NeutronDiffusion's unstructured solver)
is stored here and attached to the field's ``cell`` axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(eq=False)
class UnstructuredMesh:
    """Cells as lists of point indices, stored compressed (CSR).

    Cell ``i`` uses points ``connectivity[offsets[i]:offsets[i + 1]]``. For
    polygons these are the vertices in order. For 3-D cells they are the
    cell's distinct vertices, which is enough for centroids and slicing.
    """

    points: np.ndarray        # (n_points, 2 or 3)
    connectivity: np.ndarray  # (offsets[-1],) int
    offsets: np.ndarray       # (n_cells + 1,) int, starts at 0

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float)
        self.connectivity = np.asarray(self.connectivity, dtype=np.int64)
        self.offsets = np.asarray(self.offsets, dtype=np.int64)
        if self.points.ndim != 2 or self.points.shape[1] not in (2, 3):
            raise ValueError(f"points must be (n, 2) or (n, 3), got {self.points.shape}")
        if self.offsets.ndim != 1 or self.offsets.size < 1 or self.offsets[0] != 0:
            raise ValueError("offsets must be 1-D and start at 0")
        if self.offsets[-1] != self.connectivity.size:
            raise ValueError(
                f"offsets end at {self.offsets[-1]} but connectivity has "
                f"{self.connectivity.size} entries")
        if self.connectivity.size and (
            self.connectivity.min() < 0 or self.connectivity.max() >= len(self.points)
        ):
            raise ValueError("connectivity refers to points that do not exist")

    @property
    def n_cells(self) -> int:
        return self.offsets.size - 1

    @property
    def spatial_dim(self) -> int:
        return self.points.shape[1]

    def cell(self, i: int) -> np.ndarray:
        return self.connectivity[self.offsets[i]:self.offsets[i + 1]]

    def centroids(self) -> np.ndarray:
        """Vertex-average centre of every cell, ``(n_cells, spatial_dim)``."""
        counts = np.diff(self.offsets)
        owner = np.repeat(np.arange(self.n_cells), counts)
        sums = np.zeros((self.n_cells, self.spatial_dim))
        np.add.at(sums, owner, self.points[self.connectivity])
        return sums / np.maximum(counts, 1)[:, None]

    @classmethod
    def from_cells(cls, points, cells) -> "UnstructuredMesh":
        """Build from a list of per-cell point-index sequences."""
        cells = [np.asarray(c, dtype=np.int64).ravel() for c in cells]
        offsets = np.zeros(len(cells) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([c.size for c in cells])
        conn = np.concatenate(cells) if cells else np.zeros(0, dtype=np.int64)
        return cls(points, conn, offsets)
