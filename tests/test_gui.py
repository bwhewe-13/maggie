"""GUI smoke tests: load screen -> viewer, every plot kind draws (offscreen)."""

import numpy as np
import pytest

pytest.importorskip("pytestqt")

import maggie.gui  # noqa: F401,E402  (pins matplotlib to PySide6)
from maggie.app import Controller, parse_gui_args  # noqa: E402
from maggie.core import Field  # noqa: E402
from maggie.core.session import ArraySource, FluxSource, LoadSpec, build_session  # noqa: E402
from maggie.gui.field_view import SPECTRUM, FieldView  # noqa: E402
from maggie.gui.load_window import LoadWindow  # noqa: E402
from maggie.gui.viewer_window import ViewerWindow  # noqa: E402


@pytest.fixture
def files(tmp_path):
    np.save(tmp_path / "td.npy", np.random.default_rng(0).random((5, 8, 3)))
    np.savez(tmp_path / "xs.npz", xs_scatter=np.ones((2, 3, 3)),
             xs_fission=np.full((2, 3, 3), 0.2), medium_map=np.array([0] * 4 + [1] * 4))
    np.save(tmp_path / "ex.npy", np.linspace(0, 8, 9))
    return tmp_path


def test_load_window_to_viewer(qtbot, files):
    window = LoadWindow()
    qtbot.addWidget(window)
    window.add_flux(str(files / "td.npy"))
    # Bare 3-D array in 1D: first suggestion is ants 1D time-dependent.
    assert window.order_combo.currentText().startswith("time, x, group")
    window.scatter_picker.set_path(str(files / "xs.npz"))
    # Picking the ants npz for scattering fills fission + map from the same file.
    assert window.scatter_picker.source().key == "xs_scatter"
    assert window.fission_picker.source().key == "xs_fission"
    assert window.map_picker.source().key == "medium_map"
    window.grid_rows["x"].set_spec(
        __import__("maggie.core.session", fromlist=["GridSpec"]).GridSpec(
            "file", source=ArraySource(str(files / "ex.npy"))))

    with qtbot.waitSignal(window.loaded, timeout=2000) as blocker:
        window.load_button.click()
    session = blocker.args[0]
    viewer = ViewerWindow(session)
    qtbot.addWidget(viewer)
    assert [viewer.tabs.tabText(i) for i in range(3)] == [
        "Flux", "Scattering rate density", "Fission rate density"]
    assert set(viewer.views) == {"flux", "scatter", "fission"}
    flux_view = viewer.views["flux"]
    assert "time" in flux_view.sliders
    flux_view.sliders["time"].setValue(4)
    flux_view.group_combo.setCurrentIndex(2)
    flux_view.log_check.setChecked(True)
    flux_view.view_combo.setCurrentIndex(flux_view.view_combo.findData(SPECTRUM))
    assert "x" in flux_view.sliders


def test_load_error_stays_on_screen(qtbot, files):
    window = LoadWindow()
    qtbot.addWidget(window)
    window.add_flux(str(files / "td.npy"))
    window.dim_group.button(2).click()          # 3 axes can't be (x, y, group)+time
    window.order_combo.setEditText("time, x, group")
    window.load_button.click()
    assert "2D was selected" in window.status.text()


def test_missing_cross_sections_show_placeholder(qtbot, files):
    spec = LoadSpec(fluxes=[FluxSource(str(files / "td.npy"), dims=("time", "x", "group"))])
    viewer = ViewerWindow(build_session(spec))
    qtbot.addWidget(viewer)
    assert set(viewer.views) == {"flux"}
    assert "No scattering" in viewer.tabs.widget(1).text()


@pytest.mark.parametrize("dims, shape", [
    (("x", "y", "group"), (6, 5, 2)),
    (("time", "x", "y", "z", "group"), (3, 4, 5, 6, 2)),
    (("group",), (4,)),
    (("x", "angle", "group"), (6, 4, 2)),
])
def test_field_view_draws_every_kind(qtbot, dims, shape):
    f = Field(np.random.default_rng(1).random(shape) + 0.1, dims,
              std=np.full(shape, 0.01))
    view = FieldView([("a", f), ("b", f)], "Flux")
    qtbot.addWidget(view)
    for i in range(view.dataset_combo.count()):
        view.dataset_combo.setCurrentIndex(i)
        view.log_check.setChecked(i % 2 == 0)
    if "z" in dims:
        view.plane_combo.setCurrentText("y - z")
        assert "x" in view.sliders
    assert "Cannot draw" not in "".join(t.get_text() for t in view.figure.axes[0].texts)


def test_command_line_fills_spec(files):
    spec, go = parse_gui_args([str(files / "td.npy"), "--axes", "T,I,G",
                               "--scatter", f"{files / 'xs.npz'}:xs_scatter",
                               "--x-grid", str(files / "ex.npy"), "--view"])
    assert go and spec.fluxes[0].dims == ("time", "x", "group")
    assert spec.scatter.key == "xs_scatter" and spec.grids["x"].mode == "file"


def test_controller_swaps_windows(qtbot, files):
    spec = LoadSpec(fluxes=[FluxSource(str(files / "td.npy"), dims=("time", "x", "group"))])
    c = Controller()
    c.show_load(spec)
    qtbot.addWidget(c.load_window)
    c.load_window.load_button.click()
    assert c.load_window is None and c.viewer is not None
    qtbot.addWidget(c.viewer)
    c.viewer.reload_requested.emit(spec)        # File > Load new data
    assert c.load_window is not None
    qtbot.addWidget(c.load_window)
    assert len(c.load_window.items) == 1
