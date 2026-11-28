"""NeutronDiffusion results written by ``ndiffusion.save_result``.

The ``.npz`` holds the result's fields (``flux``, ``precursors``, ``keff``...)
plus a JSON ``metadata`` entry naming the ndiffusion version and solver.
Every solver returns flux as ``(n_cells, n_groups)``:

* 1-D solvers: the cells are ``x``.
* 2-D structured solvers: row ``i * ny + j`` is cell ``(i, j)``. Pass
  ``edges_x``/``edges_y`` (or store them as ``save_result`` metadata) to get an
  ``(x, y, group)`` field, otherwise the cells stay flattened.
* Unstructured solvers: the cells stay flattened (no mesh is saved).
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import List, Optional

import numpy as np

from maggie.core import dims as D
from maggie.core.field import Field
from maggie.io.base import CERTAIN, NO, Entry, Reader, register

# Per-cell arrays and the name of their second axis.
_ARRAYS = {"flux": D.GROUP, "precursors": "precursor"}


def _metadata(archive) -> dict:
    return json.loads(str(archive["metadata"][()]))


def _is_1d(meta: dict) -> bool:
    solver = meta.get("solver", "")
    return bool(solver) and not solver.endswith(("2D", "Unstructured2D"))


@register
class NeutronDiffusionReader(Reader):
    name = "ndiffusion"
    label = "NeutronDiffusion result"
    extensions = (".npz",)

    def sniff(self, path: Path) -> int:
        with zipfile.ZipFile(path) as archive:
            if "metadata.npy" not in archive.namelist():
                return NO
        with np.load(path, allow_pickle=False) as archive:
            return CERTAIN if "ndiffusion_version" in _metadata(archive) else NO

    def entries(self, path: Path) -> List[Entry]:
        with np.load(path, allow_pickle=False) as archive:
            meta = _metadata(archive)
            out = []
            for key, second in _ARRAYS.items():
                if key in archive.files and archive[key].ndim >= 1:
                    arr = archive[key]
                    table = arr.reshape(arr.shape[0], -1) if arr.ndim > 1 else arr[:, None]
                    first = D.X if _is_1d(meta) else D.CELL
                    out.append(Entry(key=key, shape=table.shape, dims=(first, second),
                                     label=key))
            return out

    def read(self, path: Path, key: Optional[str] = None, *, edges_x=None,
             edges_y=None, **_ignored) -> Field:
        key = key or "flux"
        with np.load(path, allow_pickle=False) as archive:
            meta = _metadata(archive)
            if key not in archive.files:
                raise ValueError(f"{path.name} has no {key!r}")
            values = np.asarray(archive[key], dtype=float)
            attrs = {"code": "NeutronDiffusion", **meta}
            for name in archive.files:
                value = archive[name]
                if name not in ("metadata",) + tuple(_ARRAYS) and value.ndim == 0:
                    attrs[name] = value.item()

        if values.ndim == 1:
            values = values[:, None]
        values = values.reshape(values.shape[0], -1)
        second = _ARRAYS.get(key, D.GROUP)

        edges_x = edges_x if edges_x is not None else meta.get("edges_x")
        edges_y = edges_y if edges_y is not None else meta.get("edges_y")
        if edges_x is not None and edges_y is not None:
            ex, ey = np.asarray(edges_x, float), np.asarray(edges_y, float)
            field = Field(values, (D.CELL, second), name=key, attrs=attrs)
            field = field.unflatten(D.CELL, (D.X, D.Y), (ex.size - 1, ey.size - 1))
            return field.assign_coords(x=ex, y=ey)
        if _is_1d(meta) or edges_x is not None:
            coords = {D.X: np.asarray(edges_x, float)} if edges_x is not None else {}
            return Field(values, (D.X, second), name=key, coords=coords, attrs=attrs)
        return Field(values, (D.CELL, second), name=key, attrs=attrs)
