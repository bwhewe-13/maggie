"""MAGGIE - Mesh-Agnostic Graphics for Group-wise Iteration and Evolution.

Visualizes flux from static and time-dependent transport and diffusion codes.

Only the Qt-free surface (data model and IO) is exported here, so
``import maggie`` never pulls in Qt. The GUI lives in ``maggie.gui``.
"""

from maggie.core import Field, UnstructuredMesh
from maggie.io import detect, entries, load, save, write_flux

__version__ = "0.2.0.dev0"

__all__ = ["Field", "UnstructuredMesh", "detect", "entries", "load", "save",
           "write_flux", "__version__"]
