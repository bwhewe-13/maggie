"""Loading flux data from any supported file, and writing the MAGGIE schema.

    >>> import maggie.io as mio
    >>> mio.detect("result.npz")           # [(NeutronDiffusion reader, 100), (array reader, 10)]
    >>> mio.entries("result.npz")          # fields in the file, no data loaded
    >>> field = mio.load("result.npz", "flux")
    >>> field = mio.load("flux.npy", preset="ants", layout="1D time-dependent")

Readers: MAGGIE schema, NeutronDiffusion results, and bare arrays
(``.npy``/``.npz``/``.csv``/``.txt``/``.h5``) with per-code presets for
ants, discrete1 and NeutronDiffusion.
"""

from maggie.io import readers as _readers  # noqa: F401  (registers readers)
from maggie.io.base import Entry, Reader, detect, entries, get_reader, load, readers, register
from maggie.io.presets import PRESETS
from maggie.io.readers.arrays import read_array
from maggie.io.schema import save, write_flux

__all__ = [
    "Entry", "Reader", "PRESETS", "detect", "entries", "get_reader", "load",
    "read_array", "readers", "register", "save", "write_flux",
]
