"""Known axis layouts of codes that save bare arrays (no dim names).

ants and discrete1 return plain numpy arrays and the usual way to keep them is
``np.save(flux)``, so the file cannot say which axis is which. A preset lists
the layouts a code produces; given an array's ``ndim`` MAGGIE narrows them to
the candidates that fit and asks only when more than one does (a 3-D ants
array is a 2-D static flux *or* a 1-D time-dependent one).

Add a code by adding an entry to :data:`PRESETS`.
"""

from __future__ import annotations

from typing import Dict, Tuple

Layout = Tuple[str, ...]

PRESETS: Dict[str, Dict[str, Layout]] = {
    # ants: spatial axes first, groups last; time-dependent solvers put the
    # step axis first; angular flux puts the ordinate before the groups.
    "ants": {
        "1D": ("x", "group"),
        "2D": ("x", "y", "group"),
        "3D": ("x", "y", "z", "group"),
        "1D time-dependent": ("time", "x", "group"),
        "2D time-dependent": ("time", "x", "y", "group"),
        "3D time-dependent": ("time", "x", "y", "z", "group"),
        "1D angular": ("x", "angle", "group"),
        "2D angular": ("x", "y", "angle", "group"),
        "1D time-dependent angular": ("time", "x", "angle", "group"),
    },
    # discrete1 is 1-D (plus 0-D infinite medium) with the same conventions.
    "discrete1": {
        "0D": ("group",),
        "1D": ("x", "group"),
        "1D time-dependent": ("time", "x", "group"),
        "1D angular": ("x", "angle", "group"),
    },
    # NeutronDiffusion returns (n_cells, n_groups) for every solver; 2-D
    # structured cells are row i * ny + j (split with Field.unflatten).
    "ndiffusion": {
        "1D": ("x", "group"),
        "2D / unstructured (flattened cells)": ("cell", "group"),
    },
}

LABELS = {"ants": "ants", "discrete1": "discrete1", "ndiffusion": "NeutronDiffusion"}


def candidates(preset: str, ndim: int) -> Dict[str, Layout]:
    """Layouts of ``preset`` that fit an ``ndim``-dimensional array."""
    try:
        layouts = PRESETS[preset]
    except KeyError:
        raise ValueError(f"Unknown preset {preset!r} (known: {', '.join(PRESETS)})") from None
    return {name: dims for name, dims in layouts.items() if len(dims) == ndim}


def resolve(preset: str, ndim: int, layout: str | None = None) -> Layout:
    """Pick the layout for an array, raising if it is missing or ambiguous."""
    if layout is not None:
        try:
            dims = PRESETS[preset][layout]
        except KeyError:
            raise ValueError(f"{preset} has no layout {layout!r}") from None
        if len(dims) != ndim:
            raise ValueError(f"{preset} layout {layout!r} has {len(dims)} dims; "
                             f"the array has {ndim}")
        return dims
    fits = candidates(preset, ndim)
    if len(fits) == 1:
        return next(iter(fits.values()))
    if not fits:
        raise ValueError(f"No {preset} layout has {ndim} dims")
    raise ValueError(f"A {ndim}-D {preset} array could be any of: "
                     f"{', '.join(fits)}. Pass layout=...")
