"""Reader interface, registry, and the top-level ``detect``/``entries``/``load``.

Every supported format is a :class:`Reader` subclass registered with
:func:`register`. A reader answers three questions about a file:

* :meth:`Reader.sniff` - how sure am I that I understand this file (0-100)?
* :meth:`Reader.entries` - which loadable fields does it hold? (metadata only)
* :meth:`Reader.read` - load one of them as a :class:`~maggie.core.field.Field`.

Sniffing lets a file pick its own reader: a NeutronDiffusion result and an
arbitrary ``.npz`` share an extension, but only one carries its metadata.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Dict, List, Optional, Tuple, Type, Union

from maggie.core.field import Field

PathLike = Union[str, os.PathLike]

# Sniff confidence levels, so readers agree on what the numbers mean.
NO = 0
EXTENSION_ONLY = 10   # right extension, contents not recognised (generic arrays)
LIKELY = 60           # contents look right but carry no explicit marker
CERTAIN = 100         # the file names its format (schema tag, solver metadata)


@dataclass(frozen=True)
class Entry:
    """One loadable field inside a file, described without loading it."""

    key: str                              # pass back to Reader.read(key=...)
    shape: Tuple[int, ...]
    dims: Optional[Tuple[str, ...]] = None  # None: reader cannot tell yet
    label: str = ""                       # human-readable name for pickers
    dtype: str = ""

    def describe(self) -> str:
        if self.dims:
            shape = " x ".join(f"{d}={n}" for d, n in zip(self.dims, self.shape))
        else:
            shape = " x ".join(str(n) for n in self.shape)
        return f"{self.label or self.key}    [{shape or 'scalar'}]"


class Reader:
    """Base class for a file-format reader. Subclass and decorate with
    :func:`register`."""

    name: ClassVar[str]                 # registry key, e.g. "ndiffusion"
    label: ClassVar[str]                # shown to users, e.g. "NeutronDiffusion result"
    extensions: ClassVar[Tuple[str, ...]]

    def sniff(self, path: Path) -> int:
        raise NotImplementedError

    def entries(self, path: Path) -> List[Entry]:
        raise NotImplementedError

    def read(self, path: Path, key: Optional[str] = None, **options) -> Field:
        raise NotImplementedError

    def default_key(self, path: Path) -> Optional[str]:
        """Entry to load when the caller gives no key: the first one."""
        found = self.entries(path)
        if not found:
            raise ValueError(f"{path.name}: no loadable data found by the {self.label} reader")
        return found[0].key

    def handles_extension(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions


_REGISTRY: Dict[str, Reader] = {}


def register(cls: Type[Reader]) -> Type[Reader]:
    _REGISTRY[cls.name] = cls()
    return cls


def readers() -> List[Reader]:
    return list(_REGISTRY.values())


def get_reader(name: str) -> Reader:
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unknown reader {name!r} (known: {known})") from None


def detect(path: PathLike) -> List[Tuple[Reader, int]]:
    """Readers that can open ``path``, most confident first."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    scored = []
    for reader in _REGISTRY.values():
        if not reader.handles_extension(path):
            continue
        try:
            score = reader.sniff(path)
        except Exception:  # a broken file must not stop other readers
            score = NO
        if score > NO:
            scored.append((reader, score))
    scored.sort(key=lambda pair: -pair[1])
    return scored


def _resolve(path: Path, reader: Union[str, Reader, None]) -> Reader:
    if isinstance(reader, Reader):
        return reader
    if reader is not None:
        return get_reader(reader)
    found = detect(path)
    if not found:
        raise ValueError(f"No reader recognises {path.name}")
    return found[0][0]


def entries(path: PathLike, reader: Union[str, Reader, None] = None) -> List[Entry]:
    """List the loadable fields in ``path`` (reader auto-detected unless given)."""
    path = Path(path)
    return _resolve(path, reader).entries(path)


def load(path: PathLike, key: Optional[str] = None,
         reader: Union[str, Reader, None] = None, **options) -> Field:
    """Load one field from ``path``.

    ``key`` picks an entry (see :func:`entries`); by default the reader's
    first entry. ``options`` go to the reader, e.g. ``dims=("x", "group")``
    or ``preset="ants"`` for bare arrays.
    """
    path = Path(path)
    rdr = _resolve(path, reader)
    if key is None:
        key = rdr.default_key(path)
    field = rdr.read(path, key, **options)
    field.attrs.setdefault("source", str(path))
    field.attrs.setdefault("reader", rdr.name)
    return field
