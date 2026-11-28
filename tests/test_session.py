"""Cross sections, rate densities, load specs and plot reductions (no Qt)."""

import numpy as np
import pytest

from maggie.core import Field
from maggie.core import views as V
from maggie.core.session import (
    ArraySource, FluxSource, GridSpec, LoadError, LoadSpec, axis_order_candidates,
    build_session,
)
from maggie.core.xs import FROM_TO, CrossSection, rate_from_array


# --------------------------------------------------------------------------- #
# Cross sections and rates
# --------------------------------------------------------------------------- #
def slab(nx=4, ng=3, nt=None):
    shape = (nx, ng) if nt is None else (nt, nx, ng)
    dims = ("x", "group") if nt is None else ("time", "x", "group")
    return Field(np.ones(shape), dims, coords={"x": np.linspace(0, 1, nx + 1)})


def test_vector_cross_section_one_material():
    rate = rate_from_array(slab(), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(rate.values[0], [1, 2, 3])
    assert rate.edges("x").size == 5  # coords kept


def test_matrix_to_from_is_summed_over_outgoing_group():
    # sigma[to, from]: out-scatter from group g is the column sum.
    m = np.array([[1.0, 0.0, 0.0], [2.0, 3.0, 0.0], [4.0, 5.0, 6.0]])
    rate = rate_from_array(slab(), m)
    np.testing.assert_allclose(rate.values[0], [7, 8, 6])
    rate_ft = rate_from_array(slab(), m, order=FROM_TO)
    np.testing.assert_allclose(rate_ft.values[0], [1, 5, 15])


def test_legendre_axis_uses_p0():
    m = np.zeros((2, 3, 3, 4))
    m[..., 0] = 1.0
    m[..., 1:] = 99.0
    xs = CrossSection.from_array(m, 3)
    assert xs.is_matrix and xs.n_materials == 2
    np.testing.assert_allclose(xs.sigma, 3.0)


def test_material_map_and_time_axis():
    xs = np.array([[1.0, 1.0, 1.0], [10.0, 20.0, 30.0]])      # (materials, G)
    flux = slab(nx=4, nt=2)
    rate = rate_from_array(flux, xs, material_map=[0, 0, 1, 1])
    assert rate.dims == ("time", "x", "group")
    np.testing.assert_allclose(rate.values[1, :, 2], [1, 1, 30, 30])


def test_2d_material_map_in_xy_order_follows_flux_axis_order():
    flux = Field(np.ones((2, 3, 1)), ("y", "x", "group"))     # y first
    mats = np.array([[0, 1], [0, 1], [1, 1]])                  # (x=3, y=2)
    rate = rate_from_array(flux, np.array([[1.0], [5.0]]), material_map=mats)
    np.testing.assert_allclose(rate.values[:, :, 0], mats.T * 4 + 1)


def test_many_materials_without_map_needs_one_per_cell():
    with pytest.raises(ValueError, match="material map"):
        rate_from_array(slab(nx=4), np.ones((2, 3)))
    rate = rate_from_array(slab(nx=4), np.arange(12.0).reshape(4, 3))  # per cell
    np.testing.assert_allclose(rate.values[:, 0], [0, 3, 6, 9])


def test_rate_errors_are_explained():
    with pytest.raises(ValueError, match="groups"):
        rate_from_array(slab(ng=3), [1.0, 2.0])
    with pytest.raises(ValueError, match="materials 0..3"):
        rate_from_array(slab(), np.ones((2, 3)), material_map=[0, 1, 2, 3])
    angular = Field(np.ones((4, 2, 3)), ("x", "angle", "group"))
    with pytest.raises(ValueError, match="scalar flux"):
        rate_from_array(angular, [1.0, 1.0, 1.0])


def test_std_scales_with_cross_section():
    f = Field(np.ones((2, 2)), ("x", "group"), std=np.full((2, 2), 0.1))
    rate = rate_from_array(f, [2.0, -3.0])
    np.testing.assert_allclose(rate.std[0], [0.2, 0.3])


# --------------------------------------------------------------------------- #
# build_session
# --------------------------------------------------------------------------- #
@pytest.fixture
def ants_files(tmp_path):
    nt, nx, ng = 3, 4, 2
    np.save(tmp_path / "flux.npy", np.ones((nt, nx, ng)))
    np.savez(tmp_path / "xs.npz", xs_scatter=np.ones((2, ng, ng)),
             xs_fission=np.full((2, ng, ng), 0.5), medium_map=np.array([0, 0, 1, 1]))
    np.save(tmp_path / "edges_x.npy", np.linspace(0, 2, nx + 1))
    np.save(tmp_path / "edges_g.npy", np.array([2e7, 1e3, 1e-5]))
    return tmp_path


def test_session_with_rates_and_grids(ants_files):
    p = ants_files
    spec = LoadSpec(
        dimension=1,
        fluxes=[FluxSource(str(p / "flux.npy"), dims=("time", "x", "group")),
                FluxSource(str(p / "flux.npy"), dims=("time", "x", "group"))],
        scatter=ArraySource(str(p / "xs.npz"), "xs_scatter"),
        fission=ArraySource(str(p / "xs.npz"), "xs_fission"),
        material_map=ArraySource(str(p / "xs.npz"), "medium_map"),
        grids={"x": GridSpec("file", source=ArraySource(str(p / "edges_x.npy"))),
               "group": GridSpec("file", source=ArraySource(str(p / "edges_g.npy"))),
               "time": GridSpec("uniform", 0.0, 1.0)},
    )
    session = build_session(spec)
    a, b = session.datasets
    assert a.label == "flux" and b.label == "flux (2)"
    np.testing.assert_allclose(a.flux.edges("x"), np.linspace(0, 2, 5))
    np.testing.assert_allclose(a.flux.centers("time"), [0, 0.5, 1])
    np.testing.assert_allclose(a.scatter.values[0, :, 0], 2.0)     # column sum of ones
    np.testing.assert_allclose(a.fission.values[0, :, 1], 1.0)
    assert [lbl for lbl, _ in session.fields("fission")] == ["flux", "flux (2)"]


def test_session_errors_name_the_input(ants_files):
    p = ants_files
    base = dict(fluxes=[FluxSource(str(p / "flux.npy"), dims=("time", "x", "group"))])
    with pytest.raises(LoadError, match="Add at least one"):
        build_session(LoadSpec())
    with pytest.raises(LoadError, match="2D was selected"):
        build_session(LoadSpec(dimension=2, **base))
    with pytest.raises(LoadError, match="not named"):
        build_session(LoadSpec(fluxes=[FluxSource(str(p / "flux.npy"))]))
    bad_grid = {"x": GridSpec("file", source=ArraySource(str(p / "edges_g.npy")))}
    with pytest.raises(LoadError, match="x grid .* needs 4 or 5"):
        build_session(LoadSpec(grids=bad_grid, **base))
    with pytest.raises(LoadError, match="Scattering cross section"):
        build_session(LoadSpec(scatter=ArraySource(str(p / "xs.npz"), "xs_scatter"), **base))


def test_flattened_2d_cells_split_by_grid_files(tmp_path):
    nx, ny = 3, 2
    flat = np.array([[10 * i + j] for i in range(nx) for j in range(ny)], float)
    np.save(tmp_path / "flux.npy", flat)
    np.save(tmp_path / "ex.npy", np.arange(nx + 1.0))
    np.save(tmp_path / "ey.npy", np.arange(ny + 1.0))
    spec = LoadSpec(dimension=2,
                    fluxes=[FluxSource(str(tmp_path / "flux.npy"), dims=("cell", "group"))],
                    grids={"x": GridSpec("file", source=ArraySource(str(tmp_path / "ex.npy"))),
                           "y": GridSpec("file", source=ArraySource(str(tmp_path / "ey.npy")))})
    f = build_session(spec).datasets[0].flux
    assert f.dims == ("x", "y", "group") and f.values[2, 1, 0] == 21


def test_axis_order_candidates():
    two = axis_order_candidates(2, 1)
    assert two[0][1] == ("x", "group") and "ants" in two[0][0]
    three = [d for _, d in axis_order_candidates(3, 1)]
    assert ("time", "x", "group") in three and ("x", "angle", "group") in three
    assert all(sum(d in "xyz" for d in dims) <= 1 for dims in three)
    assert ("x", "y", "group") in [d for _, d in axis_order_candidates(3, 2)]


# --------------------------------------------------------------------------- #
# Plot reductions
# --------------------------------------------------------------------------- #
def test_views_select_group_time_and_position():
    f = Field(np.arange(24.0).reshape(2, 4, 3), ("time", "x", "group"),
              coords={"time": [0.0, 1.0], "group": [3.0, 2.0, 1.0, 0.0]})
    line = V.spatial_view(f, V.Selection(group=1, time=0.9))
    np.testing.assert_array_equal(line.values, f.values[1, :, 1])
    total = V.spatial_view(f, V.Selection(group=V.SUM, time=0.0))
    np.testing.assert_array_equal(total.values, f.values[0].sum(axis=1))
    spec = V.spectrum_view(f, V.Selection(time=1.0, index={"x": 2}))
    x, y, _, is_edges = V.spectrum_xy(spec)
    assert is_edges and list(x) == [0, 1, 2, 3]          # ascending
    np.testing.assert_array_equal(y, f.values[1, 2, ::-1])
    held = V.over_time(f, V.Selection(group=0))
    assert held.dims == ("time", "x")
    assert V.group_label(f, 0) == "Group 0 (3 - 2)"


def test_value_range():
    assert V.value_range([0.0, 10.0]) == (-0.5, 10.5)
    lo, hi = V.value_range([0.0, 1e-3, 1.0], log=True)
    assert lo > 0 and hi > 1
    assert V.value_range([np.nan]) is None
