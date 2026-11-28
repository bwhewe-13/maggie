"""Qt-free data model: named-dimension fields and meshes."""

from maggie.core import dims
from maggie.core.field import Field
from maggie.core.mesh import UnstructuredMesh

__all__ = ["Field", "UnstructuredMesh", "dims"]
