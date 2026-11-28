"""Reducing a field to what one plot shows. No Qt, no matplotlib.

A plot shows either a *spatial* view (after fixing the group, time step and
any other axes) or an energy *spectrum* (after fixing position too). These
helpers do that selection so the GUI only draws.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from maggie.core import dims as D
from maggie.core.field import Field

SUM = None  # group selection meaning "sum over all groups"


@dataclass
class Selection:
    group: Optional[int] = SUM          # group index, or SUM
    time: Optional[float] = None        # time coordinate (nearest step is used)
    index: Dict[str, int] = field(default_factory=dict)  # any other dim -> index


def other_dims(f: Field) -> Tuple[str, ...]:
    """Axes that are neither spatial, group nor time (mu, angle, moment...)."""
    return tuple(d for d in f.dims if d not in D.SPATIAL and d not in (D.GROUP, D.TIME))


def nearest(f: Field, dim: str, value: Optional[float]) -> int:
    if value is None or not f.has(dim):
        return 0
    return int(np.argmin(np.abs(f.centers(dim) - value)))


def _fix_others(f: Field, sel: Selection, keep: Tuple[str, ...]) -> Field:
    picks = {}
    for d in f.dims:
        if d in keep:
            continue
        if d == D.TIME:
            picks[d] = nearest(f, d, sel.time)
        elif d in other_dims(f) or d in D.SPATIAL:
            picks[d] = int(np.clip(sel.index.get(d, 0), 0, f.size(d) - 1))
    return f.isel(**picks) if picks else f


def spatial_view(f: Field, sel: Selection, keep: Optional[Tuple[str, ...]] = None) -> Field:
    """Fix time, group and other axes; keep the spatial axes (or only
    ``keep``, slicing the rest at ``sel.index``, e.g. one plane of 3-D)."""
    if f.has(D.GROUP):
        f = f.sum(D.GROUP) if sel.group is SUM else f.isel(group=_clip(f, D.GROUP, sel.group))
    return _fix_others(f, sel, keep=f.spatial_dims if keep is None else keep)


def spectrum_view(f: Field, sel: Selection) -> Field:
    """Fix time, other axes and position (``sel.index`` per spatial dim)."""
    return _fix_others(f, sel, keep=(D.GROUP,))


def over_time(f: Field, sel: Selection, spectrum: bool = False,
              keep: Optional[Tuple[str, ...]] = None) -> Field:
    """Like the views above but keeping the time axis (for a steady y-range)."""
    space = f.spatial_dims if keep is None else keep
    keep = ((D.GROUP,) if spectrum else space) + (D.TIME,)
    if not spectrum and f.has(D.GROUP):
        f = f.sum(D.GROUP) if sel.group is SUM else f.isel(group=_clip(f, D.GROUP, sel.group))
    return _fix_others(f, sel, keep=keep)


def _clip(f: Field, dim: str, i: int) -> int:
    return int(np.clip(i, 0, f.size(dim) - 1))


def value_range(values: np.ndarray, log: bool = False) -> Optional[Tuple[float, float]]:
    """Finite (min, max), padded 5%; positive-only for a log scale."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if log:
        v = v[v > 0]
    if v.size == 0:
        return None
    lo, hi = float(v.min()), float(v.max())
    if log:
        return lo / 1.2, hi * 1.2
    if hi > lo:
        pad = 0.05 * (hi - lo)
        return lo - pad, hi + pad
    delta = abs(hi) * 0.05 or 1.0
    return lo - delta, hi + delta


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def group_label(f: Field, g: int) -> str:
    edges = f.edges(D.GROUP)
    if edges is not None:
        return f"Group {g} ({edges[g]:.3g} - {edges[g + 1]:.3g})"
    if D.GROUP in f.coords:
        return f"Group {g} (E = {f.coords[D.GROUP][g]:.3g})"
    return f"Group {g}"


def time_label(f: Field, i: int) -> str:
    n = f.size(D.TIME)
    if D.TIME in f.coords:
        return f"t = {f.centers(D.TIME)[i]:.4g}  ({i + 1}/{n})"
    return f"step {i + 1} of {n}"


def axis_label(f: Field, dim: str) -> str:
    units = f.attrs.get("units")
    unit = units.get(dim) if isinstance(units, dict) else None
    names = {D.GROUP: "Energy" if D.GROUP in f.coords else "Energy group",
             D.TIME: "Time", D.CELL: "Cell", D.REGION: "Region"}
    name = names.get(dim, dim)
    if dim in D.SPATIAL and dim not in (D.CELL, D.REGION) and dim not in f.coords:
        name = f"{dim} cell"
    return f"{name} [{unit}]" if unit else name


def spectrum_xy(f: Field):
    """(x, y, std, is_edges) for a 1-D group field, x ascending."""
    y = f.values
    std = f.std
    edges = f.edges(D.GROUP)
    x = edges if edges is not None else f.centers(D.GROUP)
    descending = x.size > 1 and x[-1] < x[0]
    if descending:
        x, y = x[::-1], y[::-1]
        std = None if std is None else std[::-1]
    return x, y, std, edges is not None
