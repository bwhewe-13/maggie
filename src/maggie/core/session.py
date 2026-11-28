"""What the load screen produces: a :class:`LoadSpec` turned into a :class:`Session`.

The load window only collects choices into a :class:`LoadSpec`;
:func:`build_session` does all the loading and checking here, without Qt,
so it can be tested headless and reused by a command line or a script.

A session holds one :class:`Dataset` per flux file (several files are
separate runs to compare), each with its flux and, when cross sections were
given, its scattering and fission rate densities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import maggie.io as mio
from maggie.core import dims as D
from maggie.core.field import Field
from maggie.core.xs import TO_FROM, CrossSection, reaction_rate
from maggie.io.presets import LABELS, PRESETS

STRUCTURED = (D.X, D.Y, D.Z, D.R, D.THETA, D.PHI)
GRID_DIMS = (D.GROUP, D.X, D.Y, D.Z, D.TIME)

# (key, tab title) for every quantity the viewer can show.
QUANTITIES = (
    ("flux", "Flux"),
    ("scatter", "Scattering rate density"),
    ("fission", "Fission rate density"),
)


@dataclass
class ArraySource:
    """One array in a file (``key`` picks it inside a container)."""

    path: str
    key: Optional[str] = None

    def load(self) -> np.ndarray:
        return mio.read_array(self.path, self.key or None)

    def describe(self) -> str:
        name = Path(self.path).name
        return f"{name}:{self.key}" if self.key else name


@dataclass
class FluxSource:
    path: str
    key: Optional[str] = None
    reader: Optional[str] = None
    dims: Optional[Tuple[str, ...]] = None   # names for a bare array's axes
    label: str = ""


@dataclass
class GridSpec:
    """How one axis gets its coordinates.

    ``auto`` keeps what the flux file had; ``uniform`` spaces ``start`` to
    ``stop`` evenly (bin edges for space, step times for time); ``file``
    reads edges (n+1) or centres (n) from ``source``.
    """

    mode: str = "auto"
    start: float = 0.0
    stop: float = 1.0
    source: Optional[ArraySource] = None


@dataclass
class LoadSpec:
    dimension: int = 1
    fluxes: List[FluxSource] = field(default_factory=list)
    scatter: Optional[ArraySource] = None
    fission: Optional[ArraySource] = None
    material_map: Optional[ArraySource] = None
    matrix_order: str = TO_FROM
    grids: Dict[str, GridSpec] = field(default_factory=dict)


@dataclass
class Dataset:
    label: str
    flux: Field
    scatter: Optional[Field] = None
    fission: Optional[Field] = None

    def get(self, quantity: str) -> Optional[Field]:
        return getattr(self, quantity)


@dataclass
class Session:
    spec: LoadSpec
    datasets: List[Dataset]
    notes: List[str] = field(default_factory=list)

    @property
    def dimension(self) -> int:
        return self.spec.dimension

    def fields(self, quantity: str) -> List[Tuple[str, Field]]:
        """(label, field) for every dataset that has ``quantity``."""
        return [(d.label, d.get(quantity)) for d in self.datasets
                if d.get(quantity) is not None]


# --------------------------------------------------------------------------- #
# Building
# --------------------------------------------------------------------------- #
class LoadError(ValueError):
    """A problem with one of the load-screen inputs, phrased for the user."""


def build_session(spec: LoadSpec) -> Session:
    if not spec.fluxes:
        raise LoadError("Add at least one flux file.")
    notes: List[str] = []
    datasets = []
    labels = _unique_labels(spec.fluxes)
    for src, label in zip(spec.fluxes, labels):
        try:
            options = {"dims": src.dims} if src.dims else {}
            flux = mio.load(src.path, src.key or None, reader=src.reader, **options)
            _check_axes(flux, spec.dimension)
            flux = apply_grids(flux, spec.grids, spec.dimension)
        except (ValueError, KeyError, OSError) as exc:
            raise LoadError(f"Flux '{label}': {exc}") from exc
        flux.attrs.setdefault("label", label)
        datasets.append(Dataset(label, flux))

    material_map = _load_optional(spec.material_map, "Material map")
    for quantity, source, title in (("scatter", spec.scatter, "Scattering cross section"),
                                    ("fission", spec.fission, "Fission cross section")):
        array = _load_optional(source, title)
        if array is None:
            continue
        for ds in datasets:
            try:
                xs = CrossSection.from_array(array, ds.flux.size(D.GROUP), spec.matrix_order)
                name = dict(QUANTITIES)[quantity]
                setattr(ds, quantity, reaction_rate(ds.flux, xs, material_map, name=name))
            except ValueError as exc:
                raise LoadError(f"{title} for '{ds.label}': {exc}") from exc
    return Session(spec, datasets, notes)


def _load_optional(source: Optional[ArraySource], title: str):
    if source is None or not source.path:
        return None
    try:
        return source.load()
    except (ValueError, KeyError, OSError) as exc:
        raise LoadError(f"{title} ({source.describe()}): {exc}") from exc


def _unique_labels(sources: List[FluxSource]) -> List[str]:
    labels, seen = [], {}
    for src in sources:
        base = src.label or Path(src.path).stem + (f" [{src.key}]" if src.key else "")
        seen[base] = seen.get(base, 0) + 1
        labels.append(base if seen[base] == 1 else f"{base} ({seen[base]})")
    return labels


def _check_axes(flux: Field, dimension: int) -> None:
    unnamed = [d for d in flux.dims if D.is_placeholder(d)]
    if unnamed:
        raise ValueError(f"its axes are not named yet (shape {flux.shape}); choose an axis order")
    if not flux.has(D.GROUP):
        raise ValueError(f"it has no energy group axis (axes: {', '.join(flux.dims)})")
    structured = [d for d in flux.dims if d in STRUCTURED]
    if structured and len(structured) != dimension:
        raise ValueError(
            f"it has {len(structured)} spatial axes ({', '.join(structured)}) "
            f"but {dimension}D was selected")


def apply_grids(flux: Field, grids: Dict[str, GridSpec], dimension: int) -> Field:
    """Apply the discretization choices to one flux."""
    # A flattened cell axis can be split once the spatial grids give its shape.
    spatial = (D.X, D.Y, D.Z)[:dimension]
    if (flux.has(D.CELL) and flux.mesh is None and dimension >= 2
            and all(grids.get(d, GridSpec()).mode == "file" for d in spatial)):
        arrays = [np.asarray(grids[d].source.load(), float).ravel() for d in spatial]
        n = flux.size(D.CELL)
        for sizes in ([a.size - 1 for a in arrays], [a.size for a in arrays]):
            if int(np.prod(sizes)) == n:
                flux = flux.unflatten(D.CELL, spatial, sizes)
                break
        else:
            raise ValueError(
                f"the {n} flattened cells do not match the "
                f"{' x '.join(str(a.size) for a in arrays)} spatial grid files")

    for dim, spec in grids.items():
        dim = D.normalize(dim)
        if spec.mode == "auto" or not flux.has(dim):
            continue
        n = flux.size(dim)
        if spec.mode == "uniform":
            if dim == D.GROUP:
                raise ValueError("energy groups cannot be spaced uniformly; load a grid file")
            if not spec.stop > spec.start:
                raise ValueError(f"{dim} grid: stop must be greater than start")
            count = n if dim == D.TIME else n + 1
            coords = np.linspace(spec.start, spec.stop, count)
        elif spec.mode == "file":
            if spec.source is None or not spec.source.path:
                raise ValueError(f"{dim} grid: no file chosen")
            coords = np.asarray(spec.source.load(), float).ravel()
            if coords.size not in (n, n + 1):
                raise ValueError(
                    f"{dim} grid ({spec.source.describe()}) has {coords.size} values; "
                    f"the flux has {n} {dim} entries, so it needs {n} or {n + 1}")
        else:
            raise ValueError(f"unknown grid mode {spec.mode!r}")
        flux = flux.assign_coords(**{dim: coords})
    return flux


# --------------------------------------------------------------------------- #
# Axis-order suggestions for bare arrays
# --------------------------------------------------------------------------- #
def axis_order_candidates(ndim: int, dimension: int) -> List[Tuple[str, Tuple[str, ...]]]:
    """(label, dims) orderings an ``ndim``-D bare array could have in a
    ``dimension``-D problem: preset layouts first, then generic orders."""
    found: List[Tuple[str, Tuple[str, ...]]] = []
    seen = set()

    def add(label, dims):
        if len(dims) == ndim and dims not in seen:
            seen.add(dims)
            found.append((label, dims))

    for code, layouts in PRESETS.items():
        for name, dims in layouts.items():
            n_struct = sum(d in STRUCTURED for d in dims)
            if n_struct == dimension or (D.CELL in dims and dimension >= 2):
                add(f"{LABELS.get(code, code)} {name}", tuple(dims))

    spatial = (D.X, D.Y, D.Z)[:dimension]
    for extra in ((), (D.TIME,), (D.ANGLE,), (D.TIME, D.ANGLE)):
        for space in (spatial, (D.CELL,)):
            base = space + (D.GROUP,) + extra
            if len(base) != ndim:
                continue
            for perm in permutations(base):
                # keep x before y before z; other axes may go anywhere
                order = [d for d in perm if d in space]
                if order == list(space):
                    add("", perm)
    if ndim == 1:
        add("", (D.GROUP,))
    return found
