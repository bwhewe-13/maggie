"""MAGGIE - Mesh-Agnostic Graphics for Group-wise Iteration and Evolution.

Visualizes flux from static and time-dependent transport and diffusion codes.

Only the Qt-free surface (data model and IO) is exported here, so
``import maggie`` never pulls in Qt. The GUI lives in ``maggie.gui``.
"""

from importlib.metadata import PackageNotFoundError, version

from maggie.core import Field, UnstructuredMesh
from maggie.io import detect, entries, load, save, write_flux

try:  # single source of truth: the version in pyproject.toml
    __version__ = version("maggie")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"

__all__ = ["Field", "UnstructuredMesh", "detect", "entries", "load", "save",
           "write_flux", "__version__"]
