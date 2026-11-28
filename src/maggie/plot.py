"""Matplotlib plots of flux and rate densities, without Qt.

The viewer's tabs draw with these functions, and scripts or notebooks can
call them directly, e.g. to save figures::

    import maggie
    from maggie.plot import plot

    flux = maggie.load("flux.npy", preset="ants", layout="1D time-dependent")
    ax = plot(flux)                           # last time step, summed over groups
    ax = plot(flux, group=3, step=0)          # one group, first step
    ax = plot(flux, kind="spectrum", at={"x": 500})
    ax.figure.savefig("flux.png")

    # several runs on one axes: a dict of label -> Field
    plot({"ants": flux_a, "discrete1": flux_b})

``plot`` picks the plot from the axes left after fixing the group and time
step: a line for one spatial axis, a colour map for two (a plane of a 3-D
field, see ``plane``/``at``), and an energy spectrum when there are none.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from matplotlib.colors import LogNorm

from maggie.core import dims as D
from maggie.core import views as V
from maggie.core.field import Field

Labelled = List[Tuple[str, Field]]
Data = Union[Field, Mapping[str, Field], Sequence[Tuple[str, Field]]]


# --------------------------------------------------------------------------- #
# Helpers shared with the viewer
# --------------------------------------------------------------------------- #
def title(quantity: str, ref: Field, sel: V.Selection, spectrum: bool = False) -> str:
    """``"Flux, Group 2 (...), t = 0.5"`` for the current selection."""
    parts = [quantity]
    if not spectrum:
        parts.append("all groups" if sel.group is V.SUM else V.group_label(ref, sel.group))
    if ref.has(D.TIME) and ref.size(D.TIME) > 1:
        parts.append(V.time_label(ref, V.nearest(ref, D.TIME, sel.time)).split("  (")[0])
    return ", ".join(parts)


def held_range(fields: Labelled, sel: V.Selection, keep: Optional[Tuple[str, ...]] = None,
               spectrum: bool = False, log: bool = False):
    """Value range over every time step, so the scale stays put while
    stepping through time."""
    values = [V.over_time(f, sel, spectrum=spectrum, keep=keep).values.ravel()
              for _, f in fields]
    return V.value_range(np.concatenate(values), log=log) if values else None


# --------------------------------------------------------------------------- #
# Drawing onto an existing Axes (used by the viewer)
# --------------------------------------------------------------------------- #
def draw_lines(ax, fields: Labelled, sel: V.Selection, quantity: str = "Flux", *,
               along: Optional[str] = None, std: bool = True, log: bool = False,
               ylim=None, title_text: Optional[str] = None) -> None:
    """One line per field along ``along`` (default: the only spatial axis);
    other spatial axes are fixed at ``sel.index``."""
    keep = (along,) if along else None
    for i, (label, f) in enumerate(fields):
        line = V.spatial_view(f, sel, keep=keep)
        x = line.centers(line.dims[0])
        color = f"C{i % 10}"
        ax.plot(x, line.values, marker="." if x.size <= 100 else None,
                color=color, label=label, linewidth=1.2)
        if std and line.std is not None:
            ax.fill_between(x, line.values - line.std, line.values + line.std,
                            color=color, alpha=0.2, linewidth=0)
    ref = fields[0][1]
    ax.set_xlabel(V.axis_label(ref, V.spatial_view(ref, sel, keep=keep).dims[0]))
    ax.set_ylabel(quantity)
    if log:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title_text if title_text is not None else title(quantity, ref, sel))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")


def draw_map(ax, field: Field, sel: V.Selection, plane: Tuple[str, str],
             quantity: str = "Flux", *, label: str = "", log: bool = False,
             vrange=None, colorbar: bool = True, title_text: Optional[str] = None):
    """Colour map over the two spatial axes in ``plane`` (horizontal, vertical)."""
    a, b = plane
    view = V.spatial_view(field, sel, keep=(a, b)).transpose(b, a)  # rows = vertical
    if view.edges(a) is not None and view.edges(b) is not None:
        xa, xb, shading = view.edges(a), view.edges(b), "flat"
    else:
        xa, xb, shading = view.centers(a), view.centers(b), "nearest"
    values = view.values
    if log:
        rng = vrange or V.value_range(values, log=True)
        mesh = ax.pcolormesh(xa, xb, np.where(values > 0, values, np.nan), shading=shading,
                             norm=LogNorm(*rng) if rng else None, cmap="viridis")
    else:
        vmin, vmax = vrange if vrange else (None, None)
        mesh = ax.pcolormesh(xa, xb, values, shading=shading, vmin=vmin, vmax=vmax,
                             cmap="viridis")
    if colorbar:
        ax.figure.colorbar(mesh, ax=ax, label=quantity)
    ax.set_xlabel(V.axis_label(view, a))
    ax.set_ylabel(V.axis_label(view, b))
    ax.set_aspect("equal" if a in view.coords and b in view.coords else "auto")
    text = title_text if title_text is not None else title(quantity, field, sel)
    ax.set_title(f"{label}: {text}" if label else text)
    return mesh


def draw_spectrum(ax, fields: Labelled, sel: V.Selection, quantity: str = "Flux", *,
                  std: bool = True, log: bool = False, ylim=None,
                  title_text: Optional[str] = None) -> None:
    """Value per energy group at the position in ``sel.index``; bin edges
    are drawn as steps, with a log energy axis when they span > 3 decades."""
    log_x = False
    for i, (label, f) in enumerate(fields):
        x, y, s, is_edges = V.spectrum_xy(V.spectrum_view(f, sel))
        color = f"C{i % 10}"
        if is_edges:
            ax.stairs(y, x, color=color, label=label, linewidth=1.2)
            if std and s is not None:
                ax.stairs(y + s, x, baseline=y - s, fill=True, color=color, alpha=0.2)
            log_x = log_x or (x[0] > 0 and x[-1] / x[0] > 1e3)
        else:
            ax.plot(x, y, marker=".", color=color, label=label)
    ref = fields[0][1]
    ax.set_xlabel(V.axis_label(ref, D.GROUP))
    ax.set_ylabel(quantity)
    if log_x:
        ax.set_xscale("log")
    if log:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    if title_text is None:
        where = ", ".join(f"{d} = {ref.centers(d)[sel.index.get(d, 0)]:.4g}"
                          for d in ref.spatial_dims)
        title_text = title(quantity, ref, sel, spectrum=True) + (f", {where}" if where else "")
    ax.set_title(title_text)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="best")


# --------------------------------------------------------------------------- #
# Script / notebook front end
# --------------------------------------------------------------------------- #
def _labelled(data: Data, label: Optional[str]) -> Labelled:
    if isinstance(data, Field):
        return [(label or data.attrs.get("label") or data.name, data)]
    if isinstance(data, Mapping):
        return list(data.items())
    return [(str(lbl), f) for lbl, f in data]


def plot(data: Data, quantity: Optional[str] = None, *, kind: str = "auto",
         group: Optional[int] = None, step: Optional[int] = -1,
         at: Optional[Dict[str, int]] = None, plane: Optional[Tuple[str, str]] = None,
         std: bool = True, log: bool = False, fixed_range: bool = False,
         label: Optional[str] = None, ax=None):
    """Plot one or more fields and return the matplotlib Axes.

    data         a Field, a dict ``{label: Field}``, or ``[(label, Field), ...]``
                 (``session.fields("scatter")`` gives the latter)
    quantity     y-axis / colour-bar label; defaults to the field's name
    kind         "auto", "line", "map" or "spectrum"
    group        energy group index, or None to sum over groups
    step         time-step index (negative counts from the end); ignored
                 without a time axis
    at           index along any other axis: the slice of a 3-D field, the
                 position of a spectrum, an angle... (default: the middle cell)
    plane        the two spatial axes of a map, e.g. ("x", "z"); for a line
                 through a 2-D/3-D field, its first axis is the line's
    std          shade +/-1 standard deviation when the field has one
    log          log scale for the values
    fixed_range  scale over every time step instead of just this one
    label        legend label when ``data`` is a single Field
    ax           Axes to draw on; a new figure is made if None
    """
    fields = _labelled(data, label)
    if not fields:
        raise ValueError("nothing to plot")
    ref = fields[0][1]
    quantity = quantity or ref.attrs.get("quantity") or ref.name

    sel = V.Selection(group=group)
    if ref.has(D.TIME) and step is not None:
        sel.time = float(ref.centers(D.TIME)[step])
    spatial = ref.spatial_dims
    if kind == "auto":
        kind = "spectrum" if not spatial else ("line" if len(spatial) == 1 else "map")
    if kind == "map":
        plane = tuple(D.normalize(d) for d in plane) if plane else spatial[:2]
        if len(plane) != 2 or any(d not in spatial for d in plane):
            raise ValueError(f"a map needs two of the spatial axes {spatial}, got {plane}")
    along = None
    if kind == "line" and len(spatial) > 1:
        along = D.normalize(plane[0]) if plane else spatial[0]
    shown_axes = {"line": (along,) if along else spatial, "map": plane or (),
                  "spectrum": ()}.get(kind)
    if shown_axes is None:
        raise ValueError(f"kind must be auto, line, map or spectrum, got {kind!r}")

    # Every axis that is not plotted is fixed: given index, else the middle.
    sel.index = {d: ref.size(d) // 2 for d in spatial if d not in shown_axes}
    sel.index.update({D.normalize(k): v for k, v in (at or {}).items()})

    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(figsize=(8, 5), layout="constrained")

    spectrum = kind == "spectrum"
    keep = None if spectrum else tuple(shown_axes)
    rng = (held_range(fields, sel, keep=keep, spectrum=spectrum, log=log)
           if fixed_range and ref.has(D.TIME) else None)
    if kind == "line":
        draw_lines(ax, fields, sel, quantity, along=along, std=std, log=log, ylim=rng)
    elif kind == "map":
        lbl, f = fields[0]
        draw_map(ax, f, sel, plane, quantity, label=lbl if len(fields) > 1 else "",
                 log=log, vrange=rng)
    else:
        draw_spectrum(ax, fields, sel, quantity, std=std, log=log, ylim=rng)
    return ax
