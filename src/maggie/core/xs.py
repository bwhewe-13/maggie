"""Multigroup cross sections and reaction rate densities.

A rate density here is the reaction rate by group,

    R_g(r) = Sigma_g(r) * phi_g(r),

the events caused by neutrons in group ``g``. A cross-section *matrix*
``sigma[to, from]`` (ants and discrete1 order, the same for scattering and
for ``chi (x) nu Sigma_f`` fission matrices) is first collapsed to
``Sigma_g = sum_to sigma[to, g]``: the total scattering out of ``g``, or
the total fission production from ``g``.

Accepted array shapes, for ``G`` groups and ``M`` materials:

* ``(G,)`` - one material
* ``(M, G)`` - per material
* ``(G, G)`` or ``(M, G, G)`` - matrices; a square ``(G, G)`` array is read
  as a matrix unless ``layout="vector"`` is given
* a trailing Legendre axis, ``(M, G, G, L+1)`` or ``(G, G, L+1)``; only the
  P0 moment is used

Which cells use which material comes from a material map (ants'
``medium_map``) shaped like the flux's spatial axes in ``x, y, z`` order,
or flattened in C order. ``M`` materials with no map are allowed only when
``M`` is 1 or equals the number of cells (cross sections per cell).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from maggie.core import dims as D
from maggie.core.field import Field

TO_FROM = "to_from"
FROM_TO = "from_to"


@dataclass(eq=False)
class CrossSection:
    """Per-material, per-group effective cross section ``Sigma_g``, ``(M, G)``."""

    sigma: np.ndarray
    is_matrix: bool = False

    @property
    def n_materials(self) -> int:
        return self.sigma.shape[0]

    @property
    def n_groups(self) -> int:
        return self.sigma.shape[1]

    @classmethod
    def from_array(cls, array, n_groups: int, order: str = TO_FROM,
                   layout: str = "auto") -> "CrossSection":
        """Interpret ``array`` for a ``n_groups``-group flux (see module doc)."""
        a = np.asarray(array, dtype=float)
        G = int(n_groups)
        if order not in (TO_FROM, FROM_TO):
            raise ValueError(f"order must be {TO_FROM!r} or {FROM_TO!r}, got {order!r}")
        if layout not in ("auto", "vector", "matrix"):
            raise ValueError(f"layout must be auto, vector or matrix, got {layout!r}")

        # Drop a Legendre axis: keep the P0 (isotropic) moment.
        if a.ndim == 4 and a.shape[1:3] == (G, G):
            a = a[..., 0]
        elif a.ndim == 3 and a.shape[:2] == (G, G) and a.shape[2] != G:
            a = a[..., 0]

        if a.ndim == 1:
            if a.size != G:
                raise ValueError(f"cross section has {a.size} groups; the flux has {G}")
            return cls(a[None, :])
        if a.ndim == 2:
            square = a.shape == (G, G)
            if square and layout != "vector":
                return cls(_collapse(a[None], order), is_matrix=True)
            if a.shape[1] == G:
                return cls(a)
            raise ValueError(
                f"cross section of shape {a.shape} does not fit {G} groups "
                f"(expected (G,), (materials, G), (G, G) or (materials, G, G))")
        if a.ndim == 3 and a.shape[1:] == (G, G):
            return cls(_collapse(a, order), is_matrix=True)
        raise ValueError(
            f"cross section of shape {a.shape} does not fit {G} groups "
            f"(expected (G,), (materials, G), (G, G) or (materials, G, G))")


def _collapse(matrix: np.ndarray, order: str) -> np.ndarray:
    """``(M, G, G)`` -> ``(M, G)``: sum over the outgoing ('to') group."""
    return matrix.sum(axis=1) if order == TO_FROM else matrix.sum(axis=2)


def _canonical(spatial: Sequence[str]) -> list:
    return sorted(spatial, key=D.SPATIAL.index)


def align_material_map(material_map, flux: Field) -> np.ndarray:
    """Material index per cell, shaped like ``flux``'s spatial axes in the
    order they appear in ``flux.dims``."""
    spatial = [d for d in flux.dims if d in D.SPATIAL]
    canonical = _canonical(spatial)
    shape = tuple(flux.size(d) for d in canonical)
    m = np.asarray(material_map)
    if not np.issubdtype(m.dtype, np.integer):
        if not np.allclose(m, np.round(m)):
            raise ValueError("material map must hold integer material indices")
        m = np.round(m).astype(np.int64)
    if m.shape != shape:
        if m.size != int(np.prod(shape)):
            sizes = " x ".join(f"{d}={n}" for d, n in zip(canonical, shape))
            raise ValueError(f"material map has shape {m.shape}; the flux has {sizes}")
        m = m.reshape(shape)
    return np.transpose(m, [canonical.index(d) for d in spatial])


def reaction_rate(flux: Field, xs: CrossSection, material_map=None,
                  name: str = "rate") -> Field:
    """``Sigma_g * phi_g`` on every cell, group and time step of ``flux``."""
    if not flux.has(D.GROUP):
        raise ValueError(f"{flux.name} has no {D.GROUP!r} axis")
    if flux.has(D.ANGLE):
        raise ValueError("rate densities need the scalar flux; this flux has an angle axis")
    G = flux.size(D.GROUP)
    if xs.n_groups != G:
        raise ValueError(f"cross section has {xs.n_groups} groups; the flux has {G}")

    spatial = [d for d in flux.dims if d in D.SPATIAL]
    n_cells = int(np.prod([flux.size(d) for d in spatial])) if spatial else 1
    M = xs.n_materials
    if M == 1:
        sig = xs.sigma[0]
        sig_dims = [D.GROUP]
    else:
        if material_map is None:
            if M != n_cells:
                raise ValueError(
                    f"cross section has {M} materials; load a material map "
                    f"(or give one cross section per cell, {n_cells})")
            material_map = np.arange(M)
        mats = align_material_map(material_map, flux)
        if mats.size and (mats.min() < 0 or mats.max() >= M):
            raise ValueError(
                f"material map uses materials {mats.min()}..{mats.max()}; the cross "
                f"section has {M} (0..{M - 1})")
        sig = xs.sigma[mats]
        sig_dims = spatial + [D.GROUP]

    # Broadcast sigma onto flux's axis order.
    order = [d for d in flux.dims if d in sig_dims]
    sig = np.transpose(sig, [sig_dims.index(d) for d in order])
    sig = sig.reshape([flux.size(d) if d in sig_dims else 1 for d in flux.dims])

    std = None if flux.std is None else flux.std * np.abs(sig)
    attrs = dict(flux.attrs)
    attrs["quantity"] = name
    return Field(flux.values * sig, flux.dims, name=name, coords=dict(flux.coords),
                 std=std, mesh=flux.mesh, attrs=attrs)


def rate_from_array(flux: Field, array, material_map=None, order: str = TO_FROM,
                    name: str = "rate", layout: str = "auto") -> Field:
    """Convenience: interpret ``array`` for ``flux`` and compute the rate."""
    xs = CrossSection.from_array(array, flux.size(D.GROUP), order=order, layout=layout)
    return reaction_rate(flux, xs, material_map, name=name)


def describe(xs: CrossSection, label: Optional[str] = None) -> str:
    kind = "matrix" if xs.is_matrix else "vector"
    return f"{label or 'cross section'}: {xs.n_materials} material(s) x {xs.n_groups} groups ({kind})"
