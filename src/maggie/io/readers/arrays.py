"""Bare arrays: ``.npy``, ``.npz``, ``.csv``/``.txt``/``.dat``, ``.h5``/``.hdf5``.

The fallback reader for files with no format marker. Containers can hold
several arrays, and :meth:`ArrayReader.entries` lists them without loading
the data. Axis names come from, in order:

1. ``dims=`` given by the caller (``("x", "group")`` or ``"I x G"``),
2. ``preset=`` (+ ``layout=`` when ambiguous), see :mod:`maggie.io.presets`,
3. otherwise placeholders ``dim_0, dim_1, ...`` to be named later
   (:meth:`~maggie.core.field.Field.with_dims`).

From an ``.npz``/``.h5`` container, scalars stored next to the flux (e.g.
``np.savez(path, flux=flux, keff=keff)``) become attributes, and arrays named
like ``edges_x``/``edges_g`` become coords when their length fits.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import numpy as np
from numpy.lib import format as npy_format

from maggie.core import dims as D
from maggie.core.field import Field
from maggie.io import presets
from maggie.io.base import EXTENSION_ONLY, Entry, Reader, register
from maggie.io.schema import _import_h5py

H5_EXTS = (".h5", ".hdf5")
TEXT_EXTS = (".csv", ".txt", ".dat")

# Container keys tried first when no key is given.
PREFERRED_KEYS = ("flux", "scalar_flux", "phi", "values", "data")

# Container arrays picked up as coords of the loaded field, by name.
COORD_KEYS = {
    "edges_x": D.X, "edges_y": D.Y, "edges_z": D.Z, "edges_r": D.R,
    "x": D.X, "y": D.Y, "z": D.Z, "r": D.R,
    "edges_g": D.GROUP, "energy_edges": D.GROUP, "energy_grid": D.GROUP, "energy": D.GROUP,
    "edges_t": D.TIME, "time": D.TIME, "times": D.TIME, "t": D.TIME,
}

_NPY_HEADER_READERS = {
    (1, 0): npy_format.read_array_header_1_0,
    (2, 0): npy_format.read_array_header_2_0,
}


# --------------------------------------------------------------------------- #
# Raw access, also used directly for loading separate grid files.
# --------------------------------------------------------------------------- #
def read_array(path, key: Optional[str] = None) -> np.ndarray:
    """Load one raw array from ``path`` (no dims). ``key`` picks an array in
    a container; by default a preferred name, else the first array."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        return np.asarray(np.load(path, allow_pickle=False))
    if ext in TEXT_EXTS:
        delimiter = "," if ext == ".csv" else None
        return np.atleast_1d(np.loadtxt(path, delimiter=delimiter, comments="#"))
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return np.asarray(archive[_pick_key(path, list(archive.files), key)])
    if ext in H5_EXTS:
        h5py = _import_h5py()
        with h5py.File(path, "r") as handle:
            return np.asarray(handle[_pick_key(path, _h5_datasets(handle), key)][()])
    raise ValueError(f"Unsupported file type: {ext!r}")


def _pick_key(path: Path, keys: List[str], key: Optional[str]) -> str:
    if key is not None:
        if key not in keys:
            raise ValueError(f"{path.name} has no array named {key!r}")
        return key
    if not keys:
        raise ValueError(f"{path.name} contains no arrays")
    for preferred in PREFERRED_KEYS:
        if preferred in keys:
            return preferred
    return keys[0]


def _h5_datasets(handle) -> List[str]:
    h5py = _import_h5py()
    names: List[str] = []
    handle.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
    return names


def _npz_shapes(path: Path) -> Dict[str, tuple]:
    shapes = {}
    with zipfile.ZipFile(path) as archive:
        for entry in archive.namelist():
            if not entry.endswith(".npy"):
                continue
            with archive.open(entry) as handle:
                try:
                    version = npy_format.read_magic(handle)
                    shape, _, _ = _NPY_HEADER_READERS[version](handle)
                except Exception:  # unreadable header - still offer the name
                    shape = ()
            shapes[entry[:-4]] = tuple(shape)
    return shapes


def _container_shapes(path: Path) -> Optional[Dict[str, tuple]]:
    ext = path.suffix.lower()
    if ext == ".npz":
        return _npz_shapes(path)
    if ext in H5_EXTS:
        h5py = _import_h5py()
        with h5py.File(path, "r") as handle:
            return {n: tuple(handle[n].shape) for n in _h5_datasets(handle)}
    return None


MAX_EXTRAS = 64  # companions to read; beyond this the file is not a flux dump


def _container_extras(path: Path, key: str) -> Dict[str, np.ndarray]:
    """Small companion arrays (scalars and coord candidates) next to ``key``,
    read in one pass over the container."""
    shapes = _container_shapes(path) or {}
    wanted = [k for k, s in shapes.items()
              if k != key and (len(s) == 0 or (k.split("/")[-1] in COORD_KEYS and len(s) == 1))]
    wanted = wanted[:MAX_EXTRAS]
    if not wanted:
        return {}
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {k: np.asarray(archive[k]) for k in wanted}
    h5py = _import_h5py()
    with h5py.File(path, "r") as handle:
        return {k: np.asarray(handle[k][()]) for k in wanted}


# --------------------------------------------------------------------------- #
# Reader
# --------------------------------------------------------------------------- #
@register
class ArrayReader(Reader):
    name = "array"
    label = "Array file"
    extensions = (".npy", ".npz") + TEXT_EXTS + H5_EXTS

    def sniff(self, path: Path) -> int:
        return EXTENSION_ONLY

    def entries(self, path: Path) -> List[Entry]:
        shapes = _container_shapes(path)
        if shapes is None:
            if path.suffix.lower() == ".npy":
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                return [Entry(key="", shape=tuple(arr.shape), label=path.name,
                              dtype=str(arr.dtype))]
            arr = read_array(path)
            return [Entry(key="", shape=arr.shape, label=path.name)]
        # Scalars are offered too (a keff on its own is still data), but the
        # arrays come first so the default pick is the flux.
        ordered = sorted(shapes.items(), key=lambda kv: (len(kv[1]) == 0,
                                                         kv[0] not in PREFERRED_KEYS))
        return [Entry(key=k, shape=s, label=k) for k, s in ordered]

    def default_key(self, path: Path) -> Optional[str]:
        """A preferred name, else the largest array named like a flux, else
        the largest array that is not a coordinate."""
        shapes = _container_shapes(path)
        if shapes is None:
            return ""
        for preferred in PREFERRED_KEYS:
            if preferred in shapes:
                return preferred
        arrays = {k: s for k, s in shapes.items() if len(s) > 0}
        if not arrays:
            return _pick_key(path, list(shapes), None)
        by_size = sorted(arrays, key=lambda k: -int(np.prod(arrays[k])))
        fluxy = [k for k in by_size if "flux" in k.split("/")[-1].lower()]
        data = [k for k in by_size if k.split("/")[-1] not in COORD_KEYS]
        return (fluxy or data or by_size)[0]

    def read(self, path: Path, key: Optional[str] = None, *, dims=None,
             preset: Optional[str] = None, layout: Optional[str] = None,
             coords: Optional[Mapping[str, np.ndarray]] = None,
             attrs: Optional[Mapping] = None, name: Optional[str] = None,
             **_ignored) -> Field:
        key = key or None
        raw = read_array(path, key)
        field_attrs: Dict[str, object] = {}
        found_coords: Dict[str, np.ndarray] = {}
        if key is not None:
            for k, arr in _container_extras(path, key).items():
                leaf = k.split("/")[-1]
                if arr.ndim == 0:
                    field_attrs[leaf] = arr.item()
                elif leaf in COORD_KEYS:
                    found_coords.setdefault(COORD_KEYS[leaf], arr)

        if dims is not None:
            axis_names = D.parse(dims)
        elif preset is not None:
            axis_names = presets.resolve(preset, raw.ndim, layout)
            field_attrs["code"] = presets.LABELS.get(preset, preset)
            if layout:
                field_attrs["layout"] = layout
        else:
            axis_names = D.placeholder(raw.ndim)
        if len(axis_names) != raw.ndim:
            raise ValueError(f"{len(axis_names)} dims {axis_names} given, but the "
                             f"array has shape {raw.shape}")

        sizes = dict(zip(axis_names, raw.shape))
        usable = {d: c for d, c in found_coords.items()
                  if d in sizes and c.size in (sizes[d], sizes[d] + 1)}
        usable.update(coords or {})
        field_attrs.update(attrs or {})
        label = name or (key.split("/")[-1] if key else path.stem)
        return Field(raw, axis_names, name=label, coords=usable, attrs=field_attrs)
