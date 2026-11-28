"""Core (Qt-free) domain logic for MAGGIE."""

from maggie.core import dims
from maggie.core.field import Field
from maggie.core.flux_model import FluxModel
from maggie.core.mesh import UnstructuredMesh

__all__ = ["Field", "FluxModel", "UnstructuredMesh", "dims"]
