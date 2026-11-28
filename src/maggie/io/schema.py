"""The MAGGIE file schema: a self-describing flux file any solver can write.

One layout, two containers (``.npz`` or ``.h5``/``.hdf5``)::

    __maggie__                  JSON manifest (npz entry / HDF5 root attribute)
    <field>/values              the array
    <field>/std                 optional standard deviation, same shape
    <field>/coords/<dim>        optional edges (n+1) or centres (n) per dim
    <field>/mesh/points         optional unstructured mesh for a "cell" dim
    <field>/mesh/connectivity
    <field>/mesh/offsets

The manifest records each field's dim names and attributes::

    {"format": "maggie", "version": 1, "attrs": {...},
     "fields": {"flux": {"dims": ["time", "x", "group"], "attrs": {...}}}}

Solvers write it with :func:`write_flux` (one array) or :func:`save` (several
:class:`~maggie.core.field.Field` objects). This module needs only numpy
(h5py only for ``.h5``), so a solver can depend on it without Qt.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from maggie.core.field import Field
from maggie.core.mesh import UnstructuredMesh
from maggie.io.base import CERTAIN, NO, Entry, PathLike, Reader, register

FORMAT = "maggie"
VERSION = 1
MANIFEST = "__maggie__"
H5_EXTS = (".h5", ".hdf5")


def _import_h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ValueError("Reading or writing HDF5 needs h5py (pip install h5py).") from exc
    return h5py


def _jsonable(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
def save(path: PathLike, *fields: Field, attrs: Optional[Mapping] = None) -> Path:
    """Write ``fields`` to ``path`` in the MAGGIE schema.

    The container follows the extension: ``.h5``/``.hdf5`` gives HDF5, and
    anything else gives ``.npz`` (the suffix is added if missing).
    """
    if not fields:
        raise ValueError("save() needs at least one Field")
    path = Path(path)
    is_h5 = path.suffix.lower() in H5_EXTS
    if not is_h5 and path.suffix.lower() != ".npz":
        path = path.with_name(path.name + ".npz")

    arrays: Dict[str, np.ndarray] = {}
    manifest = {"format": FORMAT, "version": VERSION,
                "attrs": dict(attrs or {}), "fields": {}}
    for f in fields:
        if "/" in f.name or not f.name:
            raise ValueError(f"Field names must be non-empty without '/': {f.name!r}")
        if f.name in manifest["fields"]:
            raise ValueError(f"Duplicate field name {f.name!r}")
        manifest["fields"][f.name] = {"dims": list(f.dims), "attrs": dict(f.attrs)}
        arrays[f"{f.name}/values"] = f.values
        if f.std is not None:
            arrays[f"{f.name}/std"] = f.std
        for dim, c in f.coords.items():
            arrays[f"{f.name}/coords/{dim}"] = c
        if f.mesh is not None:
            arrays[f"{f.name}/mesh/points"] = f.mesh.points
            arrays[f"{f.name}/mesh/connectivity"] = f.mesh.connectivity
            arrays[f"{f.name}/mesh/offsets"] = f.mesh.offsets
    text = json.dumps(manifest, default=_jsonable)

    if is_h5:
        h5py = _import_h5py()
        with h5py.File(path, "w") as handle:
            handle.attrs[MANIFEST] = text
            for key, array in arrays.items():
                handle.create_dataset(key, data=np.asarray(array))
    else:
        np.savez(path, **{MANIFEST: np.array(text)}, **arrays)
    return path


def write_flux(path: PathLike, flux, dims: Sequence[str], *, name: str = "flux",
               std=None, coords: Optional[Mapping[str, np.ndarray]] = None,
               attrs: Optional[Mapping] = None, **coord_kwargs) -> Path:
    """Write one array with named dims. Meant to be called by a solver::

        write_flux("slab.h5", flux, dims=("x", "group"),
                   x=edges_x, group=edges_g,
                   attrs={"code": "ants", "keff": keff})

    Coords may be passed as ``coords={...}`` or as keyword arguments named
    after the dim. Each is bin edges (length n+1) or centres (length n).
    """
    merged = dict(coords or {})
    merged.update(coord_kwargs)
    field = Field(np.asarray(flux), tuple(dims), name=name, std=std,
                  coords=merged, attrs=dict(attrs or {}))
    return save(path, field)


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
class _Container:
    """Uniform ``manifest`` + ``get(key)`` over an open npz or HDF5 file."""

    def __init__(self, path: Path):
        self.path = path
        self._h5 = path.suffix.lower() in H5_EXTS
        if self._h5:
            self._file = _import_h5py().File(path, "r")
            raw = self._file.attrs[MANIFEST]
        else:
            self._file = np.load(path, allow_pickle=False)
            raw = self._file[MANIFEST][()]
        if isinstance(raw, bytes):
            raw = raw.decode()
        self.manifest = json.loads(str(raw))
        if self.manifest.get("format") != FORMAT:
            raise ValueError(f"{path.name} is not a MAGGIE file")

    def __contains__(self, key: str) -> bool:
        return key in self._file

    def get(self, key: str) -> np.ndarray:
        return np.asarray(self._file[key][()])

    def shape(self, key: str):
        return tuple(self._file[key].shape)

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@register
class MaggieReader(Reader):
    name = "maggie"
    label = "MAGGIE file"
    extensions = (".npz",) + H5_EXTS

    def sniff(self, path: Path) -> int:
        if path.suffix.lower() in H5_EXTS:
            h5py = _import_h5py()
            with h5py.File(path, "r") as handle:
                return CERTAIN if MANIFEST in handle.attrs else NO
        with zipfile.ZipFile(path) as archive:
            return CERTAIN if f"{MANIFEST}.npy" in archive.namelist() else NO

    def entries(self, path: Path) -> List[Entry]:
        with _Container(path) as box:
            out = []
            for name, meta in box.manifest["fields"].items():
                out.append(Entry(key=name, shape=box.shape(f"{name}/values"),
                                 dims=tuple(meta["dims"]), label=name))
            return out

    def read(self, path: Path, key: Optional[str] = None, **options) -> Field:
        with _Container(path) as box:
            fields = box.manifest["fields"]
            key = key or next(iter(fields))
            if key not in fields:
                raise ValueError(f"{path.name} has no field {key!r} (has: {', '.join(fields)})")
            meta = fields[key]
            dims = tuple(meta["dims"])
            coords = {d: box.get(f"{key}/coords/{d}") for d in dims
                      if f"{key}/coords/{d}" in box}
            std = box.get(f"{key}/std") if f"{key}/std" in box else None
            mesh = None
            if f"{key}/mesh/points" in box:
                mesh = UnstructuredMesh(box.get(f"{key}/mesh/points"),
                                        box.get(f"{key}/mesh/connectivity"),
                                        box.get(f"{key}/mesh/offsets"))
            attrs = dict(box.manifest.get("attrs", {}))
            attrs.update(meta.get("attrs", {}))
            return Field(box.get(f"{key}/values"), dims, name=key, coords=coords,
                         std=std, mesh=mesh, attrs=attrs)
