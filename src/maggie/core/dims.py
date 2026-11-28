"""Canonical dimension names shared by every reader and the GUI.

A :class:`~maggie.core.field.Field` labels each array axis with one of these
names, so code downstream never has to know which solver wrote the file.
Readers may use other names for axes MAGGIE has no special meaning for (an
solver-specific axis, for instance); those still load and
can be sliced, they just get no special treatment.
"""

from __future__ import annotations

from typing import Iterable, Tuple

# Structured spatial axes (cell-centred values; coords are edges or centres).
X, Y, Z = "x", "y", "z"
R, THETA, PHI = "r", "theta", "phi"      # cylindrical / spherical meshes
# One axis over the cells of a flattened or unstructured mesh.
CELL = "cell"
# One axis over geometric regions with no mesh attached (e.g. material
# regions or flat source regions). Coords, if any, are region ids.
REGION = "region"

GROUP = "group"          # energy group (coords: edges, len G+1, or centres)
GROUP_OUT = "group_out"  # outgoing energy group (scattering-matrix tallies)
TIME = "time"            # time step / time bin
ANGLE = "angle"          # discrete ordinate
MOMENT = "moment"        # flux moment (Legendre / spherical harmonic)
MU = "mu"                # polar-cosine bin
AZI = "azi"              # azimuthal bin
POLAR = "polar"          # polar-angle bin

SPATIAL = (X, Y, Z, R, THETA, PHI, CELL, REGION)

# Short / legacy spellings accepted wherever a user types a dimension name.
# ``I``/``G``/``T`` are the labels MAGGIE 0.1 used.
ALIASES = {
    "i": X, "j": Y, "k": Z,
    "g": GROUP, "e": GROUP, "energy": GROUP, "groups": GROUP,
    "t": TIME, "step": TIME, "steps": TIME,
    "n": ANGLE, "angles": ANGLE, "ordinate": ANGLE,
    "m": MOMENT, "moments": MOMENT,
    "cells": CELL, "fsr": REGION, "regions": REGION,
}


def normalize(name: str) -> str:
    """Map a user-typed dimension name to its canonical spelling."""
    key = name.strip().lower()
    return ALIASES.get(key, key)


def parse(spec) -> Tuple[str, ...]:
    """Parse a dimension ordering into canonical names.

    Accepts a sequence (``("I", "G")``) or a string (``"I x G"``,
    ``"time,x,group"``, ``"T I G"``). Raises ``ValueError`` on duplicates.
    """
    if isinstance(spec, str):
        names: Iterable[str] = _split(spec)
    else:
        names = spec
    dims = tuple(normalize(n) for n in names)
    if len(set(dims)) != len(dims):
        raise ValueError(f"Duplicate dimension in {spec!r}")
    return dims


def _split(text: str):
    """Split ``"I x G"``, ``"time,x,group"`` or ``"time x y group"``.

    ``x`` is both a dim name and the classic ordering separator, so it counts
    as a separator only when it alternates with names (``a x b x c``).
    """
    if "," in text:
        return [p.strip() for p in text.split(",") if p.strip()]
    tokens = text.split()
    if len(tokens) >= 3 and len(tokens) % 2 == 1 and all(
        t.lower() == "x" for t in tokens[1::2]
    ):
        return tokens[0::2]
    return tokens


def placeholder(ndim: int) -> Tuple[str, ...]:
    """Names for axes whose meaning is not known yet (``dim_0``, ``dim_1``...)."""
    return tuple(f"dim_{i}" for i in range(ndim))


def is_placeholder(name: str) -> bool:
    return name.startswith("dim_")
