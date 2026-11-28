"""One tab of the viewer: controls plus a matplotlib plot of one quantity.

The same widget shows flux, scattering rate density or fission rate density
for every loaded dataset. What it draws depends on the axes left after the
group, time step and any other axes are fixed:

* one spatial axis - a line per dataset (overlaid), with a +/-1 sigma band
  when the field has a standard deviation;
* two spatial axes - a colour map of the selected dataset;
* three spatial axes - a colour map of one plane, with a slice slider;
* spectrum view - flux per energy group at a chosen position.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget,
)

from maggie.core import dims as D
from maggie.core import views as V
from maggie.core.field import Field
from maggie.gui.widgets import DimSlider

ALL = -1  # dataset combo: overlay every dataset
SPATIAL, SPECTRUM = "spatial", "spectrum"
PLANES = {"x - y": (D.X, D.Y), "x - z": (D.X, D.Z), "y - z": (D.Y, D.Z)}


class FieldView(QWidget):
    def __init__(self, fields: List[Tuple[str, Field]], quantity: str, parent=None):
        super().__init__(parent)
        self.fields = fields
        self.quantity = quantity
        self.sliders: Dict[str, DimSlider] = {}
        self._build()
        self._rebuild()

    # -- construction ------------------------------------------------------- #
    def _build(self) -> None:
        self.dataset_combo = QComboBox()
        self.view_combo = QComboBox()
        self.view_combo.addItem("Spatial", SPATIAL)
        self.view_combo.addItem("Spectrum", SPECTRUM)
        self.group_combo = QComboBox()
        self.plane_combo = QComboBox()
        self.plane_combo.addItems(PLANES.keys())
        self.log_check = QCheckBox("Log scale")
        self.hold_check = QCheckBox("Fixed y-range")
        self.hold_check.setChecked(True)
        self.std_check = QCheckBox("\u00b11\u03c3 band")
        self.std_check.setChecked(True)

        if len(self.fields) > 1:
            self.dataset_combo.addItem("All datasets", ALL)
        for i, (label, _) in enumerate(self.fields):
            self.dataset_combo.addItem(label, i)

        top = QHBoxLayout()
        self._labelled(top, "Dataset", self.dataset_combo)
        self._labelled(top, "View", self.view_combo)
        self._labelled(top, "Group", self.group_combo)
        self.plane_label = self._labelled(top, "Plane", self.plane_combo)
        top.addStretch(1)
        for check in (self.log_check, self.hold_check, self.std_check):
            top.addWidget(check)

        self.slider_box = QVBoxLayout()
        self.slider_box.setContentsMargins(0, 0, 0, 0)
        self.note = QLabel("")
        self.note.setProperty("role", "muted")

        self.figure = Figure(figsize=(8, 5), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        toolbar = NavigationToolbar2QT(self.canvas, self)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(self.slider_box)
        layout.addWidget(toolbar)
        layout.addWidget(self.canvas, stretch=1)
        layout.addWidget(self.note)

        self.dataset_combo.currentIndexChanged.connect(lambda _: self._rebuild())
        self.view_combo.currentIndexChanged.connect(lambda _: self._rebuild())
        self.plane_combo.currentIndexChanged.connect(lambda _: self._rebuild())
        self.group_combo.currentIndexChanged.connect(lambda _: self.redraw())
        for check in (self.log_check, self.hold_check, self.std_check):
            check.toggled.connect(lambda _: self.redraw())

    @staticmethod
    def _labelled(layout, text, widget) -> QLabel:
        label = QLabel(text)
        layout.addWidget(label)
        layout.addWidget(widget)
        return label

    # -- state -------------------------------------------------------------- #
    def reference(self) -> Field:
        choice = self.dataset_combo.currentData()
        return self.fields[0 if choice in (None, ALL) else choice][1]

    def view(self) -> str:
        if not self.reference().spatial_dims:
            return SPECTRUM
        return self.view_combo.currentData()

    def plotted_dims(self) -> Tuple[str, ...]:
        """Spatial axes the plot shows (the rest are fixed by sliders)."""
        spatial = self.reference().spatial_dims
        if self.view() == SPECTRUM:
            return ()
        if len(spatial) >= 3:
            a, b = PLANES[self.plane_combo.currentText()]
            return tuple(d for d in spatial if d in (a, b))
        return spatial

    def shown(self) -> List[Tuple[str, Field]]:
        """Datasets drawn now: all compatible ones when overlaying lines."""
        choice = self.dataset_combo.currentData()
        if choice not in (None, ALL):
            return [self.fields[choice]]
        ref = self.reference()
        if self.view() == SPATIAL and len(self.plotted_dims()) >= 2:
            return [self.fields[0]]
        return [(lbl, f) for lbl, f in self.fields if self._compatible(ref, f)]

    def _compatible(self, ref: Field, f: Field) -> bool:
        if self.view() == SPECTRUM:
            return True
        same_space = f.spatial_dims == ref.spatial_dims
        groups_ok = (self.group_combo.currentData() is V.SUM
                     or f.size(D.GROUP) == ref.size(D.GROUP))
        return same_space and groups_ok

    def selection(self) -> V.Selection:
        ref = self.reference()
        sel = V.Selection(group=self.group_combo.currentData())
        for dim, slider in self.sliders.items():
            if dim == D.TIME:
                sel.time = float(ref.centers(D.TIME)[slider.value()])
            else:
                sel.index[dim] = slider.value()
        return sel

    # -- controls that depend on the dataset/view --------------------------- #
    def _rebuild(self) -> None:
        ref = self.reference()
        is_3d = len(ref.spatial_dims) >= 3 and self.view() == SPATIAL
        self.plane_combo.setVisible(is_3d)
        self.plane_label.setVisible(is_3d)
        self.view_combo.setEnabled(bool(ref.spatial_dims))
        self.group_combo.setEnabled(self.view() == SPATIAL)
        self.std_check.setVisible(any(f.std is not None for _, f in self.fields))

        previous = self.group_combo.currentData()
        self.group_combo.blockSignals(True)
        self.group_combo.clear()
        self.group_combo.addItem("All groups (sum)", V.SUM)
        for g in range(ref.size(D.GROUP)):
            self.group_combo.addItem(V.group_label(ref, g), g)
        if previous is not None and previous < ref.size(D.GROUP):
            self.group_combo.setCurrentIndex(previous + 1)
        self.group_combo.blockSignals(False)

        old = {d: s.value() for d, s in self.sliders.items()}
        for slider in self.sliders.values():
            self.slider_box.removeWidget(slider)
            slider.deleteLater()
        self.sliders = {}
        fixed: List[str] = []
        if ref.has(D.TIME) and ref.size(D.TIME) > 1:
            fixed.append(D.TIME)
        fixed += [d for d in ref.spatial_dims if d not in self.plotted_dims()]
        fixed += [d for d in V.other_dims(ref) if ref.size(d) > 1]
        for dim in fixed:
            n = ref.size(dim)
            label = {D.TIME: "Time"}.get(dim, f"{dim}" if dim in V.other_dims(ref)
                                         else f"{dim} position")
            slider = DimSlider(label, n)
            start = old.get(dim, n // 2 if dim in D.SPATIAL else 0)
            slider.setValue(min(start, n - 1))
            slider.valueChanged.connect(lambda _v, d=dim: self._slider_moved(d))
            self.sliders[dim] = slider
            self.slider_box.addWidget(slider)
            self._label_slider(dim)
        self.hold_check.setVisible(D.TIME in self.sliders)
        self.redraw()

    def _slider_moved(self, dim: str) -> None:
        self._label_slider(dim)
        self.redraw()

    def _label_slider(self, dim: str) -> None:
        ref = self.reference()
        i = self.sliders[dim].value()
        if dim == D.TIME:
            text = V.time_label(ref, i)
        elif dim in ref.coords:
            text = f"{dim} = {ref.centers(dim)[i]:.4g}  ({i + 1}/{ref.size(dim)})"
        else:
            text = f"{i + 1}/{ref.size(dim)}"
        self.sliders[dim].setText(text)

    # -- drawing ------------------------------------------------------------ #
    def redraw(self) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        notes: List[str] = []
        try:
            if self.view() == SPECTRUM:
                self._draw_spectrum(ax)
            elif len(self.plotted_dims()) >= 2:
                self._draw_map(ax)
            else:
                self._draw_lines(ax, notes)
        except (ValueError, KeyError, IndexError) as exc:
            ax.clear()
            ax.text(0.5, 0.5, f"Cannot draw: {exc}", ha="center", va="center",
                    transform=ax.transAxes, color="gray", wrap=True)
        self.note.setText("   ".join(notes))
        self.canvas.draw_idle()

    def _title(self, sel: V.Selection, ref: Field, spectrum: bool = False) -> str:
        parts = [self.quantity]
        if not spectrum:
            parts.append("all groups" if sel.group is V.SUM else V.group_label(ref, sel.group))
        if D.TIME in self.sliders:
            parts.append(V.time_label(ref, self.sliders[D.TIME].value()).split("  (")[0])
        return ", ".join(parts)

    def _held_range(self, sel: V.Selection, spectrum: bool = False):
        if not (self.hold_check.isChecked() and D.TIME in self.sliders):
            return None
        keep = None if spectrum else self.plotted_dims()
        values = [V.over_time(f, sel, spectrum=spectrum, keep=keep).values
                  for _, f in self.shown()]
        return V.value_range(np.concatenate([v.ravel() for v in values]),
                             log=self.log_check.isChecked())

    def _draw_lines(self, ax, notes: List[str]) -> None:
        sel = self.selection()
        ref = self.reference()
        shown = self.shown()
        hidden = len(self.fields) - len(shown)
        if self.dataset_combo.currentData() == ALL and hidden:
            notes.append(f"{hidden} dataset(s) hidden: different spatial axes or group count "
                         "(choose 'All groups (sum)' or pick one dataset).")
        for i, (label, f) in enumerate(shown):
            line = V.spatial_view(f, sel)
            dim = line.dims[0]
            x = line.centers(dim)
            color = f"C{i % 10}"
            ax.plot(x, line.values, marker="." if x.size <= 100 else None,
                    color=color, label=label, linewidth=1.2)
            if line.std is not None and self.std_check.isChecked():
                ax.fill_between(x, line.values - line.std, line.values + line.std,
                                color=color, alpha=0.2, linewidth=0)
        dim = V.spatial_view(ref, sel).dims[0]
        ax.set_xlabel(V.axis_label(ref, dim))
        ax.set_ylabel(self.quantity)
        if self.log_check.isChecked():
            ax.set_yscale("log")
        held = self._held_range(sel)
        if held:
            ax.set_ylim(*held)
        ax.set_title(self._title(sel, ref))
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    def _draw_map(self, ax) -> None:
        sel = self.selection()
        label, f = self.shown()[0]
        plane = V.spatial_view(f, sel, keep=self.plotted_dims())
        a, b = self.plotted_dims()
        plane = plane.transpose(b, a)  # rows = vertical axis
        xa = plane.edges(a) if plane.edges(a) is not None else plane.centers(a)
        xb = plane.edges(b) if plane.edges(b) is not None else plane.centers(b)
        shading = "flat" if (plane.edges(a) is not None and plane.edges(b) is not None) else "nearest"
        if shading == "nearest":
            xa, xb = plane.centers(a), plane.centers(b)
        held = self._held_range(sel)
        values = plane.values
        if self.log_check.isChecked():
            rng = held or V.value_range(values, log=True)
            norm = LogNorm(*rng) if rng else None
            mesh = ax.pcolormesh(xa, xb, np.where(values > 0, values, np.nan),
                                 shading=shading, norm=norm, cmap="viridis")
        else:
            vmin, vmax = held if held else (None, None)
            mesh = ax.pcolormesh(xa, xb, values, shading=shading, vmin=vmin, vmax=vmax,
                                 cmap="viridis")
        self.figure.colorbar(mesh, ax=ax, label=self.quantity)
        ax.set_xlabel(V.axis_label(plane, a))
        ax.set_ylabel(V.axis_label(plane, b))
        ax.set_aspect("equal" if a in plane.coords and b in plane.coords else "auto")
        ax.set_title(f"{label}: {self._title(sel, f)}")

    def _draw_spectrum(self, ax) -> None:
        sel = self.selection()
        ref = self.reference()
        log_x = False
        for i, (label, f) in enumerate(self.shown()):
            spec = V.spectrum_view(f, sel)
            x, y, std, is_edges = V.spectrum_xy(spec)
            color = f"C{i % 10}"
            if is_edges:
                ax.stairs(y, x, color=color, label=label, linewidth=1.2)
                if std is not None and self.std_check.isChecked():
                    ax.stairs(y + std, x, baseline=y - std, fill=True, color=color, alpha=0.2)
                log_x = log_x or (x[0] > 0 and x[-1] / x[0] > 1e3)
            else:
                ax.plot(x, y, marker=".", color=color, label=label)
        ax.set_xlabel(V.axis_label(ref, D.GROUP))
        ax.set_ylabel(self.quantity)
        if log_x:
            ax.set_xscale("log")
        if self.log_check.isChecked():
            ax.set_yscale("log")
        held = self._held_range(sel, spectrum=True)
        if held:
            ax.set_ylim(*held)
        where = ", ".join(f"{d} = {ref.centers(d)[sel.index.get(d, 0)]:.4g}"
                          for d in ref.spatial_dims)
        ax.set_title(self._title(sel, ref, spectrum=True) + (f", {where}" if where else ""))
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(loc="best")
