"""The one data type every reader produces: :class:`Field`.

A field is an n-dimensional array whose axes are *named* (see
:mod:`maggie.core.dims`), plus whatever context the file had: coordinates per
axis, a standard deviation for Monte Carlo tallies, an unstructured mesh for a
``cell`` axis, and free-form attributes (code, keff, units...).

Coordinates follow one rule: an axis of length ``n`` takes coords of length
``n + 1`` (bin edges) or ``n`` (point values or centres). Use
:meth:`Field.edges` and :meth:`Field.centers` instead of checking yourself.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from maggie.core import dims as D
from maggie.core.mesh import UnstructuredMesh

Index = Union[int, slice, Sequence[int], np.ndarray]


@dataclass(eq=False)
class Field:
    values: np.ndarray
    dims: Tuple[str, ...]
    name: str = "flux"
    coords: Dict[str, np.ndarray] = field(default_factory=dict)
    std: Optional[np.ndarray] = None
    mesh: Optional[UnstructuredMesh] = None
    attrs: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values)
        self.dims = D.parse(self.dims) if self.dims else ()
        if len(self.dims) != self.values.ndim:
            raise ValueError(
                f"{self.name}: {len(self.dims)} dims {self.dims} given for an "
                f"array of shape {self.values.shape}")
        if self.std is not None:
            self.std = np.asarray(self.std)
            if self.std.shape != self.values.shape:
                raise ValueError(
                    f"{self.name}: std shape {self.std.shape} does not match "
                    f"values shape {self.values.shape}")
        self.coords = {D.normalize(k): np.asarray(v).ravel()
                       for k, v in self.coords.items() if v is not None}
        for dim, c in self.coords.items():
            if dim not in self.dims:
                raise ValueError(f"{self.name}: coords given for missing dim {dim!r}")
            n = self.size(dim)
            if c.size not in (n, n + 1):
                raise ValueError(
                    f"{self.name}: {dim!r} has {n} entries, so its coords need "
                    f"{n} (centres) or {n + 1} (edges) values, got {c.size}")
        if self.mesh is not None:
            if D.CELL not in self.dims:
                raise ValueError(f"{self.name}: a mesh needs a {D.CELL!r} dim")
            if self.mesh.n_cells != self.size(D.CELL):
                raise ValueError(
                    f"{self.name}: mesh has {self.mesh.n_cells} cells but the "
                    f"{D.CELL!r} dim has {self.size(D.CELL)}")

    # -- shape -------------------------------------------------------------- #
    @property
    def shape(self) -> Tuple[int, ...]:
        return self.values.shape

    @property
    def ndim(self) -> int:
        return self.values.ndim

    @property
    def sizes(self) -> Dict[str, int]:
        return dict(zip(self.dims, self.values.shape))

    def has(self, dim: str) -> bool:
        return D.normalize(dim) in self.dims

    def axis(self, dim: str) -> int:
        dim = D.normalize(dim)
        try:
            return self.dims.index(dim)
        except ValueError:
            raise KeyError(f"{self.name} has no {dim!r} dim (dims: {self.dims})") from None

    def size(self, dim: str) -> int:
        return self.values.shape[self.axis(dim)]

    @property
    def spatial_dims(self) -> Tuple[str, ...]:
        return tuple(d for d in self.dims if d in D.SPATIAL)

    @property
    def is_time_dependent(self) -> bool:
        return D.TIME in self.dims and self.size(D.TIME) > 1

    # -- coordinates -------------------------------------------------------- #
    def edges(self, dim: str) -> Optional[np.ndarray]:
        """Bin edges (length n+1) for ``dim``, or ``None`` if only centres are known."""
        dim = D.normalize(dim)
        c = self.coords.get(dim)
        return c if c is not None and c.size == self.size(dim) + 1 else None

    def centers(self, dim: str) -> np.ndarray:
        """Coordinate per entry of ``dim``: midpoints of edges, the given
        centres, or the index ``0..n-1`` when the file had no coords."""
        dim = D.normalize(dim)
        n = self.size(dim)
        c = self.coords.get(dim)
        if c is None:
            return np.arange(n, dtype=float)
        if c.size == n + 1:
            return 0.5 * (c[:-1] + c[1:])
        return c

    # -- reshaping ---------------------------------------------------------- #
    def _new(self, values, dims, std, coords, mesh=None, **kw) -> "Field":
        return replace(self, values=values, dims=tuple(dims), std=std,
                       coords=coords, mesh=mesh, attrs=dict(self.attrs), **kw)

    def rename(self, mapping: Mapping[str, str]) -> "Field":
        """Rename dims, e.g. to name placeholder ``dim_0`` axes."""
        mapping = {D.normalize(k): D.normalize(v) for k, v in mapping.items()}
        dims = tuple(mapping.get(d, d) for d in self.dims)
        coords = {mapping.get(k, k): v for k, v in self.coords.items()}
        mesh = self.mesh if D.CELL in dims else None
        return self._new(self.values, dims, self.std, coords, mesh)

    def with_dims(self, dims) -> "Field":
        """Relabel every axis at once (the array is not moved)."""
        return self.rename(dict(zip(self.dims, D.parse(dims))))

    def transpose(self, *dims: str) -> "Field":
        """Reorder axes. Dims left out keep their relative order at the end."""
        wanted = [D.normalize(d) for d in dims]
        order = wanted + [d for d in self.dims if d not in wanted]
        perm = [self.axis(d) for d in order]
        std = None if self.std is None else self.std.transpose(perm)
        return self._new(self.values.transpose(perm), order, std,
                         dict(self.coords), self.mesh)

    def isel(self, **indexers: Index) -> "Field":
        """Select by integer position along named dims.

        An integer drops the dim; a slice or index array keeps it (and
        subsets its coords). ``field.isel(time=-1, group=slice(0, 3))``.
        """
        index = [slice(None)] * self.ndim
        coords = dict(self.coords)
        drop = set()
        for dim, ix in indexers.items():
            dim = D.normalize(dim)
            ax = self.axis(dim)
            index[ax] = ix
            c = coords.pop(dim, None)
            if np.ndim(ix) == 0 and not isinstance(ix, slice):
                drop.add(dim)
                continue
            if c is not None:
                coords[dim] = _subset_coords(c, self.size(dim), ix)
        values = self.values[tuple(index)]
        std = None if self.std is None else self.std[tuple(index)]
        dims = [d for d in self.dims if d not in drop]
        mesh = self.mesh if D.CELL in dims and D.CELL not in indexers else None
        return self._new(values, dims, std, coords, mesh)

    def sum(self, dim: str) -> "Field":
        """Sum over ``dim``. Standard deviations add in quadrature (the
        entries are assumed independent)."""
        ax = self.axis(dim)
        values = self.values.sum(axis=ax)
        std = None if self.std is None else np.sqrt((self.std ** 2).sum(axis=ax))
        dims = [d for d in self.dims if d != D.normalize(dim)]
        coords = {k: v for k, v in self.coords.items() if k != D.normalize(dim)}
        mesh = self.mesh if D.CELL in dims else None
        return self._new(values, dims, std, coords, mesh)

    def squeeze(self) -> "Field":
        """Drop every dim of length 1."""
        keep = {d: 0 for d, n in self.sizes.items() if n == 1}
        return self.isel(**keep) if keep else self

    def unflatten(self, dim: str, new_dims: Sequence[str],
                  shape: Sequence[int], order: str = "C") -> "Field":
        """Split one axis into several, e.g. NeutronDiffusion's flattened 2-D
        ``cell`` axis (row ``i * ny + j``) into ``("x", "y")`` with ``(nx, ny)``.
        Use ``order="F"`` when the first new dim varies fastest."""
        ax = self.axis(dim)
        new_dims = D.parse(new_dims)
        shape = tuple(int(s) for s in shape)
        if int(np.prod(shape)) != self.values.shape[ax]:
            raise ValueError(
                f"Cannot split {dim!r} of length {self.values.shape[ax]} into {shape}")

        def split(a):
            moved = np.moveaxis(a, ax, -1)
            out = moved.reshape(moved.shape[:-1] + shape, order=order)
            return np.moveaxis(out, range(out.ndim - len(shape), out.ndim),
                               range(ax, ax + len(shape)))

        dims = list(self.dims[:ax]) + list(new_dims) + list(self.dims[ax + 1:])
        coords = {k: v for k, v in self.coords.items() if k != D.normalize(dim)}
        std = None if self.std is None else split(self.std)
        return self._new(split(self.values), dims, std, coords)

    def assign_coords(self, **coords) -> "Field":
        merged = dict(self.coords)
        merged.update({D.normalize(k): v for k, v in coords.items() if v is not None})
        return self._new(self.values, self.dims, self.std, merged, self.mesh)

    # -- display ------------------------------------------------------------ #
    def describe(self) -> str:
        shape = " x ".join(f"{d}={n}" for d, n in self.sizes.items()) or "scalar"
        extra = []
        if self.std is not None:
            extra.append("std")
        if self.mesh is not None:
            extra.append(f"mesh({self.mesh.n_cells} cells)")
        tail = f"  [{', '.join(extra)}]" if extra else ""
        return f"{self.name}: {shape}{tail}"

    def __repr__(self) -> str:
        return f"<Field {self.describe()}>"


def _subset_coords(c: np.ndarray, n: int, ix) -> Optional[np.ndarray]:
    """Coords for a slice/index-array selection along an axis of length ``n``."""
    if c.size == n:
        return c[ix]
    # Edges: keep the edges of each selected bin. Contiguous unit-step
    # selections keep shared edges; anything else falls back to centres.
    picked = np.arange(n)[ix]
    if picked.size and np.all(np.diff(picked) == 1):
        return c[picked[0]:picked[-1] + 2]
    return 0.5 * (c[:-1] + c[1:])[picked]
