"""maggie.plot: matplotlib-only plots (Agg backend, no Qt)."""

import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.collections import QuadMesh  # noqa: E402

from maggie import Field  # noqa: E402
from maggie.plot import plot  # noqa: E402


def td_1d(nt=4, nx=10, ng=3):
    values = np.arange(nt * nx * ng, dtype=float).reshape(nt, nx, ng) + 1
    return Field(values, ("time", "x", "group"),
                 coords={"time": np.linspace(0, 1, nt), "x": np.linspace(0, 5, nx + 1),
                         "group": np.logspace(7, -5, ng + 1)},
                 std=np.full((nt, nx, ng), 0.5))


def test_line_defaults_to_last_step_summed_over_groups():
    f = td_1d()
    ax = plot(f)
    (line,) = ax.get_lines()
    np.testing.assert_allclose(line.get_ydata(), f.values[-1].sum(axis=1))
    np.testing.assert_allclose(line.get_xdata(), f.centers("x"))
    assert ax.collections            # the std band
    assert "t = 1" in ax.get_title() and ax.get_xlabel() == "x"


def test_group_step_log_and_fixed_range():
    f = td_1d()
    ax = plot(f, group=1, step=0, log=True, fixed_range=True, std=False)
    np.testing.assert_allclose(ax.get_lines()[0].get_ydata(), f.values[0, :, 1])
    assert ax.get_yscale() == "log" and not ax.collections
    lo, hi = ax.get_ylim()
    assert hi >= f.values[:, :, 1].max()      # range covers every step


def test_several_datasets_overlay():
    f = td_1d()
    ax = plot({"ants": f, "discrete1": f}, quantity="Scalar flux")
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["ants", "discrete1"]
    assert ax.get_ylabel() == "Scalar flux"


def test_spectrum_at_position():
    f = td_1d()
    ax = plot(f, kind="spectrum", at={"x": 2}, step=1)
    assert ax.get_xscale() == "log"          # edges span 12 decades
    assert "x = " in ax.get_title()


def test_maps_2d_and_3d():
    f2 = Field(np.random.default_rng(0).random((6, 5, 2)), ("x", "y", "group"),
               coords={"x": np.linspace(0, 1, 7), "y": np.linspace(0, 1, 6)})
    ax = plot(f2)
    assert any(isinstance(c, QuadMesh) for c in ax.collections)
    f3 = Field(np.ones((3, 4, 5, 2)), ("x", "y", "z", "group"))
    ax = plot(f3, plane=("y", "z"), at={"x": 0})
    mesh = next(c for c in ax.collections if isinstance(c, QuadMesh))
    assert mesh.get_array().shape == (5, 4)  # rows = z, columns = y
    with pytest.raises(ValueError, match="two of the spatial axes"):
        plot(f3, plane=("x", "time"))


def test_line_through_2d_field():
    f2 = Field(np.arange(12.0).reshape(4, 3, 1), ("x", "y", "group"))
    ax = plot(f2, kind="line", plane=("y",), at={"x": 2})
    np.testing.assert_allclose(ax.get_lines()[0].get_ydata(), [6, 7, 8])


def test_plotting_never_imports_qt(tmp_path):
    code = (
        "import sys, numpy as np, matplotlib; matplotlib.use('Agg')\n"
        "from maggie import Field\nfrom maggie.plot import plot\n"
        "plot(Field(np.ones((5, 2)), ('x', 'group'))).figure.savefig(sys.argv[1])\n"
        "assert 'PySide6' not in sys.modules, 'PySide6 was imported'\n"
    )
    out = tmp_path / "flux.png"
    subprocess.run([sys.executable, "-c", code, str(out)], check=True)
    assert out.stat().st_size > 0
