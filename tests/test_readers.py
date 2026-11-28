"""Readers: detection, entries and loading for every supported format.

Each format is exercised on a small file written here in that format's
layout, so the tests run anywhere without the codes installed.
"""

import json

import h5py
import numpy as np
import pytest

import maggie.io as mio
from maggie.core import Field, UnstructuredMesh


def best(path):
    return mio.detect(path)[0][0].name


# --------------------------------------------------------------------------- #
# MAGGIE schema
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ext", [".npz", ".h5"])
def test_schema_round_trip(tmp_path, ext):
    mesh = UnstructuredMesh.from_cells([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]])
    flux = Field(np.arange(6.0).reshape(3, 2), ("time", "group"),
                 std=np.full((3, 2), 0.1), coords={"group": [3.0, 2.0, 1.0]},
                 attrs={"keff": np.float64(1.0012), "code": "ants"})
    power = Field(np.ones((1, 4)), ("cell", "time"), name="power", mesh=mesh)
    path = mio.save(tmp_path / f"run{ext}", flux, power, attrs={"problem": "slab"})

    assert best(path) == "maggie"
    assert [e.key for e in mio.entries(path)] == ["flux", "power"]
    got = mio.load(path)
    np.testing.assert_array_equal(got.values, flux.values)
    np.testing.assert_array_equal(got.std, flux.std)
    np.testing.assert_array_equal(got.edges("group"), [3.0, 2.0, 1.0])
    assert got.dims == ("time", "group")
    assert got.attrs["keff"] == pytest.approx(1.0012)
    assert got.attrs["problem"] == "slab"
    p = mio.load(path, "power")
    assert p.mesh.n_cells == 1 and p.dims == ("cell", "time")


def test_write_flux_adds_npz_suffix_and_coord_kwargs(tmp_path):
    path = mio.write_flux(tmp_path / "out", np.ones((4, 2)), dims=("x", "group"),
                          x=np.linspace(0, 1, 5), attrs={"code": "discrete1"})
    assert path.suffix == ".npz"
    f = mio.load(path)
    assert f.edges("x").size == 5 and f.attrs["code"] == "discrete1"


# --------------------------------------------------------------------------- #
# Bare arrays + presets
# --------------------------------------------------------------------------- #
def test_npy_without_dims_gets_placeholders(tmp_path):
    np.save(tmp_path / "f.npy", np.zeros((5, 3)))
    f = mio.load(tmp_path / "f.npy")
    assert f.dims == ("dim_0", "dim_1")
    assert f.with_dims("I x G").dims == ("x", "group")


def test_explicit_dims_string(tmp_path):
    np.save(tmp_path / "f.npy", np.zeros((3, 5, 2)))
    assert mio.load(tmp_path / "f.npy", dims="T x I x G").dims == ("time", "x", "group")


def test_preset_unambiguous_and_ambiguous(tmp_path):
    np.save(tmp_path / "two.npy", np.zeros((5, 3)))
    np.save(tmp_path / "three.npy", np.zeros((4, 5, 3)))
    assert mio.load(tmp_path / "two.npy", preset="ants").dims == ("x", "group")
    with pytest.raises(ValueError, match="could be any of"):
        mio.load(tmp_path / "three.npy", preset="ants")
    f = mio.load(tmp_path / "three.npy", preset="ants", layout="1D time-dependent")
    assert f.dims == ("time", "x", "group") and f.attrs["code"] == "ants"
    # discrete1 has only one 3-D scalar layout... plus angular, so still ambiguous
    assert mio.load(tmp_path / "three.npy", preset="discrete1",
                    layout="1D time-dependent").dims == ("time", "x", "group")


def test_npz_companions_become_attrs_and_coords(tmp_path):
    path = tmp_path / "c5g7.npz"
    np.savez(path, flux=np.ones((4, 2)), keff=1.18, edges_x=np.linspace(0, 1, 5),
             edges_g=np.array([1.0, 2.0]))  # 2 values for 2 groups: centres
    assert best(path) == "array"
    f = mio.load(path, preset="ants")
    assert f.attrs["keff"] == pytest.approx(1.18)
    assert f.edges("x").size == 5
    np.testing.assert_array_equal(f.centers("group"), [1.0, 2.0])
    assert mio.entries(path)[0].key == "flux"


def test_csv_and_h5_arrays(tmp_path):
    np.savetxt(tmp_path / "f.csv", np.arange(6.0).reshape(3, 2), delimiter=",")
    assert mio.load(tmp_path / "f.csv", dims="I x G").shape == (3, 2)
    with h5py.File(tmp_path / "f.h5", "w") as h:
        h["results/phi"] = np.ones((2, 3))
        h["other"] = np.zeros(7)
    assert best(tmp_path / "f.h5") == "array"
    assert mio.load(tmp_path / "f.h5", "results/phi").shape == (2, 3)


# --------------------------------------------------------------------------- #
# NeutronDiffusion
# --------------------------------------------------------------------------- #
def nd_file(path, flux, **meta):
    meta = {"ndiffusion_version": "1.1.0", "result_type": "DiffusionResult", **meta}
    np.savez(path, metadata=np.array(json.dumps(meta)), flux=flux, keff=1.05)
    return path


def test_ndiffusion_1d(tmp_path):
    path = nd_file(tmp_path / "r.npz", np.ones((6, 2)), solver="KEigenSolver")
    assert best(path) == "ndiffusion"
    f = mio.load(path)
    assert f.dims == ("x", "group") and f.attrs["keff"] == pytest.approx(1.05)


def test_ndiffusion_2d_unflattens_with_edges(tmp_path):
    nx, ny = 3, 2
    flux = np.array([[10 * i + j, 0] for i in range(nx) for j in range(ny)], dtype=float)
    path = nd_file(tmp_path / "r.npz", flux, solver="KEigenSolver2D")
    assert mio.load(path).dims == ("cell", "group")
    f = mio.load(path, edges_x=np.arange(nx + 1.0), edges_y=np.arange(ny + 1.0))
    assert f.dims == ("x", "y", "group") and f.values[2, 1, 0] == 21
    assert f.edges("y").size == ny + 1


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def test_unknown_reader_and_missing_file(tmp_path):
    with pytest.raises(ValueError, match="Unknown reader"):
        mio.get_reader("nope")
    with pytest.raises(FileNotFoundError):
        mio.detect(tmp_path / "missing.h5")


def test_load_records_source_and_reader(tmp_path):
    np.save(tmp_path / "f.npy", np.zeros(3))
    f = mio.load(tmp_path / "f.npy", dims="x")
    assert f.attrs["reader"] == "array" and f.attrs["source"].endswith("f.npy")
