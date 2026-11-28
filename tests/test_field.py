"""Field, dims and mesh: the Qt-free data model."""

import numpy as np
import pytest

from maggie.core import Field, UnstructuredMesh
from maggie.core import dims as D


def cube(nt=3, nx=4, ng=2):
    values = np.arange(nt * nx * ng, dtype=float).reshape(nt, nx, ng)
    return Field(values, ("time", "x", "group"),
                 coords={"x": np.linspace(0, 4, nx + 1), "group": [10.0, 1.0]})


# -- dims ------------------------------------------------------------------- #
@pytest.mark.parametrize("spec, expected", [
    ("I x G", ("x", "group")),
    ("T,I,G", ("time", "x", "group")),
    ("time x y group", ("time", "x", "y", "group")),
    (("cell", "E"), ("cell", "group")),
    ("x", ("x",)),
])
def test_parse_dims(spec, expected):
    assert D.parse(spec) == expected


def test_parse_rejects_duplicates():
    with pytest.raises(ValueError):
        D.parse("I x x")


# -- construction ----------------------------------------------------------- #
def test_dims_must_match_ndim():
    with pytest.raises(ValueError, match="dims"):
        Field(np.zeros((2, 3)), ("x",))


def test_coords_must_be_edges_or_centres():
    with pytest.raises(ValueError, match="coords"):
        Field(np.zeros(4), ("x",), coords={"x": np.zeros(7)})


def test_std_shape_checked():
    with pytest.raises(ValueError, match="std"):
        Field(np.zeros((2, 3)), ("x", "group"), std=np.zeros((3, 2)))


def test_edges_and_centers():
    f = cube()
    assert f.edges("x").size == 5
    np.testing.assert_allclose(f.centers("x"), [0.5, 1.5, 2.5, 3.5])
    assert f.edges("group") is None                      # 2 values for 2 groups
    np.testing.assert_allclose(f.centers("group"), [10.0, 1.0])
    np.testing.assert_allclose(f.centers("time"), [0, 1, 2])  # no coords: index


# -- selection and reduction ------------------------------------------------ #
def test_isel_integer_drops_dim():
    f = cube().isel(time=-1)
    assert f.dims == ("x", "group")
    np.testing.assert_array_equal(f.values, cube().values[-1])


def test_isel_slice_keeps_matching_edges():
    f = cube().isel(x=slice(1, 3))
    np.testing.assert_allclose(f.edges("x"), [1, 2, 3])


def test_isel_fancy_index_falls_back_to_centres():
    f = cube().isel(x=[0, 2])
    assert f.edges("x") is None
    np.testing.assert_allclose(f.centers("x"), [0.5, 2.5])


def test_sum_adds_std_in_quadrature():
    f = Field(np.ones((2, 3)), ("x", "group"), std=np.full((2, 3), 2.0))
    s = f.sum("group")
    np.testing.assert_allclose(s.values, [3, 3])
    np.testing.assert_allclose(s.std, [np.sqrt(12)] * 2)


def test_transpose_moves_values_and_std():
    f = Field(np.arange(6.0).reshape(2, 3), ("x", "group"), std=np.arange(6.0).reshape(2, 3))
    t = f.transpose("group")
    assert t.dims == ("group", "x")
    np.testing.assert_array_equal(t.values, f.values.T)
    np.testing.assert_array_equal(t.std, f.std.T)


def test_squeeze_and_rename():
    f = Field(np.zeros((1, 5)), ("dim_0", "dim_1")).with_dims("T I")
    assert f.dims == ("time", "x")
    assert f.squeeze().dims == ("x",)


def test_unflatten_matches_row_major_cells():
    # NeutronDiffusion: row i * ny + j is cell (i, j).
    nx, ny, ng = 3, 4, 2
    flat = np.array([[100 * i + 10 * j + g for g in range(ng)]
                     for i in range(nx) for j in range(ny)], dtype=float)
    f = Field(flat, ("cell", "group")).unflatten("cell", ("x", "y"), (nx, ny))
    assert f.dims == ("x", "y", "group")
    assert f.values[2, 3, 1] == 231


# -- mesh ------------------------------------------------------------------- #
def test_mesh_centroids_and_field_check():
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [2, 0]], dtype=float)
    mesh = UnstructuredMesh.from_cells(pts, [[0, 1, 2, 3], [1, 4, 2]])
    np.testing.assert_allclose(mesh.centroids(), [[0.5, 0.5], [4 / 3, 1 / 3]])
    Field(np.zeros((2, 3)), ("cell", "group"), mesh=mesh)
    with pytest.raises(ValueError, match="cells"):
        Field(np.zeros((5, 3)), ("cell", "group"), mesh=mesh)


def test_mesh_rejects_bad_connectivity():
    with pytest.raises(ValueError):
        UnstructuredMesh(np.zeros((3, 2)), [0, 1, 9], [0, 3])
