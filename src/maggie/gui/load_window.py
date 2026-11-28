"""Screen 1: choose flux files, cross sections and discretizations.

The window only gathers choices into a :class:`~maggie.core.session.LoadSpec`.
:func:`~maggie.core.session.build_session` does the loading; on success the
window emits :attr:`LoadWindow.loaded` with the session, and on failure it
shows the reason and stays open.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Signal
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QFileDialog, QFormLayout, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QPushButton,
    QRadioButton, QVBoxLayout, QWidget,
)

import maggie.io as mio
from maggie.constants import APP_NAME
from maggie.core import dims as D
from maggie.core.session import (
    FluxSource, GridSpec, LoadError, LoadSpec, axis_order_candidates, build_session,
)
from maggie.core.xs import FROM_TO, TO_FROM
from maggie.gui.widgets import ARRAY_FILTER, ArrayPicker

SEP = "   -   "  # between an axis order and its description in the combo


class FluxItem:
    """One flux file in the list, with the choices made for it."""

    def __init__(self, path: str, key: Optional[str] = None,
                 dims=None, label: str = ""):
        self.path = str(path)
        found = mio.detect(self.path)
        if not found:
            raise ValueError(f"no reader recognises {Path(path).name}")
        self.reader = found[0][0]
        self.entries = self.reader.entries(Path(self.path))
        if not self.entries:
            raise ValueError(f"{Path(path).name} holds no arrays")
        keys = [e.key for e in self.entries]
        self.key = key if key in keys else self.reader.default_key(Path(self.path))
        self.order_text: Optional[str] = ", ".join(dims) if dims else None
        self.label = label

    @property
    def is_bare(self) -> bool:
        return self.reader.name == "array"

    def entry(self):
        for e in self.entries:
            if e.key == self.key:
                return e
        return self.entries[0]

    def title(self) -> str:
        name = Path(self.path).name
        return self.label or (f"{name} [{self.key}]" if self.key and len(self.entries) > 1 else name)


class GridRow(QWidget):
    """Mode (from flux file / uniform / file) + its inputs, for one axis."""

    def __init__(self, dim: str, allow_uniform: bool = True, parent=None):
        super().__init__(parent)
        self.dim = dim
        self.mode = QComboBox()
        self.mode.addItem("From flux file", "auto")
        if allow_uniform:
            self.mode.addItem("Uniform", "uniform")
        self.mode.addItem("Load file", "file")
        self.start = QLineEdit("0")
        self.stop = QLineEdit("1")
        for edit in (self.start, self.stop):
            edit.setValidator(QDoubleValidator())
            edit.setMaximumWidth(90)
        self.picker = ArrayPicker(placeholder="Edges (n+1) or centres (n)")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.mode)
        self.range_box = QWidget()
        r = QHBoxLayout(self.range_box)
        r.setContentsMargins(0, 0, 0, 0)
        r.addWidget(QLabel("from"))
        r.addWidget(self.start)
        r.addWidget(QLabel("to"))
        r.addWidget(self.stop)
        r.addStretch(1)
        layout.addWidget(self.range_box, stretch=1)
        layout.addWidget(self.picker, stretch=1)
        self.mode.currentIndexChanged.connect(self._sync)
        self._sync()

    def _sync(self) -> None:
        mode = self.mode.currentData()
        self.range_box.setVisible(mode == "uniform")
        self.picker.setVisible(mode == "file")

    def set_spec(self, spec: GridSpec) -> None:
        index = self.mode.findData(spec.mode)
        self.mode.setCurrentIndex(max(0, index))
        self.start.setText(f"{spec.start:g}")
        self.stop.setText(f"{spec.stop:g}")
        if spec.source is not None:
            self.picker.set_path(spec.source.path, spec.source.key)

    def spec(self) -> GridSpec:
        def num(edit, default):
            try:
                return float(edit.text())
            except ValueError:
                return default
        return GridSpec(self.mode.currentData(), num(self.start, 0.0), num(self.stop, 1.0),
                        self.picker.source())


class LoadWindow(QWidget):
    loaded = Signal(object)  # Session

    def __init__(self, spec: Optional[LoadSpec] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} - Load Data")
        self.resize(1100, 720)
        self.items: List[FluxItem] = []
        self._build()
        if spec is not None:
            self.set_spec(spec)
        self._sync_dimension()
        self._show_item()

    # -- layout ------------------------------------------------------------- #
    def _build(self) -> None:
        root = QVBoxLayout(self)
        columns = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(self._problem_box())
        left.addWidget(self._flux_box(), stretch=1)
        right = QVBoxLayout()
        right.addWidget(self._xs_box())
        right.addWidget(self._grid_box())
        right.addStretch(1)
        columns.addLayout(left, stretch=1)
        columns.addLayout(right, stretch=1)
        root.addLayout(columns, stretch=1)

        bottom = QHBoxLayout()
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("role", "muted")
        self.load_button = QPushButton("Load")
        self.load_button.setDefault(True)
        self.load_button.clicked.connect(self.load)
        bottom.addWidget(self.status, stretch=1)
        bottom.addWidget(self.load_button)
        root.addLayout(bottom)

    def _problem_box(self) -> QWidget:
        box = QGroupBox("Problem")
        row = QHBoxLayout(box)
        row.addWidget(QLabel("Spatial dimension"))
        self.dim_group = QButtonGroup(self)
        for d in (1, 2, 3):
            button = QRadioButton(f"{d}D")
            self.dim_group.addButton(button, d)
            row.addWidget(button)
        self.dim_group.button(1).setChecked(True)
        self.dim_group.idClicked.connect(lambda _: self._sync_dimension())
        row.addStretch(1)
        return box

    def _flux_box(self) -> QWidget:
        box = QGroupBox("Flux files")
        layout = QVBoxLayout(box)
        self.flux_list = QListWidget()
        self.flux_list.currentRowChanged.connect(lambda _: self._show_item())
        buttons = QHBoxLayout()
        add = QPushButton("Add files...")
        add.clicked.connect(self._add_files)
        self.remove_button = QPushButton("Remove")
        self.remove_button.clicked.connect(self._remove_file)
        buttons.addWidget(add)
        buttons.addWidget(self.remove_button)
        buttons.addStretch(1)
        layout.addWidget(self.flux_list, stretch=1)
        layout.addLayout(buttons)

        self.detail = QWidget()
        form = QFormLayout(self.detail)
        form.setContentsMargins(0, 6, 0, 0)
        self.format_label = QLabel("")
        self.format_label.setProperty("role", "muted")
        self.entry_combo = QComboBox()
        self.entry_combo.currentIndexChanged.connect(self._entry_changed)
        self.order_combo = QComboBox()
        self.order_combo.setEditable(True)
        self.order_combo.setToolTip(
            "Name each axis of the array in stored order, e.g. 'time, x, group'.\n"
            "x y z = space, group = energy, time = time step, angle = ordinate.")
        self.order_combo.currentTextChanged.connect(self._order_changed)
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText("Name shown in plot legends")
        self.label_edit.textEdited.connect(self._label_changed)
        form.addRow("Format", self.format_label)
        form.addRow("Array", self.entry_combo)
        form.addRow("Axis order", self.order_combo)
        form.addRow("Label", self.label_edit)
        layout.addWidget(self.detail)
        return box

    def _xs_box(self) -> QWidget:
        box = QGroupBox("Cross sections (optional)")
        form = QFormLayout(box)
        self.scatter_picker = ArrayPicker(("scatter",), "Scattering cross section")
        self.fission_picker = ArrayPicker(("fission", "nusigf"), "Fission cross section")
        self.map_picker = ArrayPicker(("medium_map", "material", "map"),
                                      "Material index per cell")
        self.order_box = QComboBox()
        self.order_box.addItem("sigma[to, from]  (ants, discrete1)", TO_FROM)
        self.order_box.addItem("sigma[from, to]", FROM_TO)
        self.scatter_picker.changed.connect(lambda: self._fill_companions(self.scatter_picker))
        self.fission_picker.changed.connect(lambda: self._fill_companions(self.fission_picker))
        form.addRow("Scattering", self.scatter_picker)
        form.addRow("Fission", self.fission_picker)
        form.addRow("Material map", self.map_picker)
        form.addRow("Matrix order", self.order_box)
        hint = QLabel("Accepted shapes: G, M x G, G x G, M x G x G")
        hint.setProperty("role", "muted")
        form.addRow(hint)
        return box

    def _grid_box(self) -> QWidget:
        box = QGroupBox("Discretizations")
        grid = QGridLayout(box)
        self.grid_rows = {
            D.GROUP: GridRow(D.GROUP, allow_uniform=False),
            D.X: GridRow(D.X), D.Y: GridRow(D.Y), D.Z: GridRow(D.Z),
            D.TIME: GridRow(D.TIME),
        }
        names = {D.GROUP: "Energy", D.X: "x", D.Y: "y", D.Z: "z", D.TIME: "Time"}
        self.grid_labels = {}
        for i, (dim, row) in enumerate(self.grid_rows.items()):
            label = QLabel(names[dim])
            self.grid_labels[dim] = label
            grid.addWidget(label, i, 0)
            grid.addWidget(row, i, 1)
        grid.setColumnStretch(1, 1)
        return box

    # -- flux list ---------------------------------------------------------- #
    def dimension(self) -> int:
        return self.dim_group.checkedId()

    def add_flux(self, path: str, key=None, dims=None, label: str = "") -> FluxItem:
        item = FluxItem(path, key, dims, label)
        self.items.append(item)
        self.flux_list.addItem(item.title())
        self.flux_list.setCurrentRow(len(self.items) - 1)
        self.show_message("")
        return item

    def _add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose flux files", "", ARRAY_FILTER)
        errors = []
        for path in paths:
            try:
                self.add_flux(path)
            except (ValueError, OSError) as exc:
                errors.append(f"{Path(path).name}: {exc}")
        if errors:
            self.show_message("; ".join(errors), error=True)

    def _remove_file(self) -> None:
        row = self.flux_list.currentRow()
        if row >= 0:
            self.items.pop(row)
            self.flux_list.takeItem(row)
            self._show_item()

    def _current(self) -> Optional[FluxItem]:
        row = self.flux_list.currentRow()
        return self.items[row] if 0 <= row < len(self.items) else None

    def _show_item(self) -> None:
        item = self._current()
        self.detail.setEnabled(item is not None)
        self.remove_button.setEnabled(item is not None)
        for w in (self.entry_combo, self.order_combo):
            w.blockSignals(True)
            w.clear()
        if item is not None:
            self.format_label.setText(
                "Plain array (set the axis order)" if item.is_bare else item.reader.label)
            for e in item.entries:
                self.entry_combo.addItem(e.describe(), e.key)
            self.entry_combo.setCurrentIndex(max(0, self.entry_combo.findData(item.key)))
            self.label_edit.setText(item.label)
            self._fill_orders(item)
        else:
            self.format_label.setText("")
            self.label_edit.clear()
        self.detail.layout().setRowVisible(
            self.entry_combo, item is not None and len(item.entries) > 1)
        for w in (self.entry_combo, self.order_combo):
            w.blockSignals(False)

    def _fill_orders(self, item: FluxItem) -> None:
        self.order_combo.clear()
        entry = item.entry()
        if not item.is_bare and entry.dims:
            self.order_combo.addItem(", ".join(entry.dims) + SEP + "from file")
            self.order_combo.setEnabled(False)
            return
        self.order_combo.setEnabled(True)
        for label, dims in axis_order_candidates(len(entry.shape), self.dimension()):
            text = ", ".join(dims) + (SEP + label if label else "")
            self.order_combo.addItem(text)
        if item.order_text:
            self.order_combo.setEditText(item.order_text)

    def _entry_changed(self, _index) -> None:
        item = self._current()
        if item is None:
            return
        item.key = self.entry_combo.currentData()
        item.order_text = None
        self.flux_list.currentItem().setText(item.title())
        self.order_combo.blockSignals(True)
        self._fill_orders(item)
        self.order_combo.blockSignals(False)

    def _order_changed(self, text: str) -> None:
        item = self._current()
        if item is not None and item.is_bare:
            item.order_text = text.split(SEP)[0].strip() or None

    def _label_changed(self, text: str) -> None:
        item = self._current()
        if item is not None:
            item.label = text.strip()
            self.flux_list.currentItem().setText(item.title())

    def _item_dims(self, item: FluxItem):
        if not item.is_bare:
            return None
        text = item.order_text
        if not text:
            candidates = axis_order_candidates(len(item.entry().shape), self.dimension())
            if not candidates:
                return None
            return candidates[0][1]
        return D.parse(text)

    # -- cross sections ----------------------------------------------------- #
    def _fill_companions(self, picker: ArrayPicker) -> None:
        """Picking an ants-style .npz for one cross section fills in the
        others from the same file when it holds them."""
        source = picker.source()
        if source is None:
            return
        keys = picker.keys()
        for other, hints in ((self.scatter_picker, ("scatter",)),
                             (self.fission_picker, ("fission", "nusigf")),
                             (self.map_picker, ("medium_map", "material"))):
            if other is picker or other.source() is not None:
                continue
            match = next((k for h in hints for k in keys if h in k.lower()), None)
            if match is not None:
                other.blockSignals(True)
                other.set_path(source.path, match)
                other.blockSignals(False)

    # -- dimension ---------------------------------------------------------- #
    def _sync_dimension(self) -> None:
        d = self.dimension()
        for dim, visible in ((D.Y, d >= 2), (D.Z, d >= 3)):
            self.grid_rows[dim].setVisible(visible)
            self.grid_labels[dim].setVisible(visible)
        item = self._current()
        if item is not None:
            self.order_combo.blockSignals(True)
            self._fill_orders(item)
            self.order_combo.blockSignals(False)

    # -- spec --------------------------------------------------------------- #
    def spec(self) -> LoadSpec:
        d = self.dimension()
        fluxes = [FluxSource(it.path, it.key or None, it.reader.name, self._item_dims(it),
                             it.label) for it in self.items]
        visible = {D.GROUP, D.X, D.TIME} | ({D.Y} if d >= 2 else set()) | ({D.Z} if d >= 3 else set())
        grids = {dim: row.spec() for dim, row in self.grid_rows.items() if dim in visible}
        return LoadSpec(dimension=d, fluxes=fluxes,
                        scatter=self.scatter_picker.source(),
                        fission=self.fission_picker.source(),
                        material_map=self.map_picker.source(),
                        matrix_order=self.order_box.currentData(), grids=grids)

    def set_spec(self, spec: LoadSpec) -> None:
        self.dim_group.button(spec.dimension).setChecked(True)
        for src in spec.fluxes:
            self.add_flux(src.path, src.key, src.dims, src.label)
        for picker, source in ((self.scatter_picker, spec.scatter),
                               (self.fission_picker, spec.fission),
                               (self.map_picker, spec.material_map)):
            if source is not None:
                picker.blockSignals(True)
                picker.set_path(source.path, source.key)
                picker.blockSignals(False)
        self.order_box.setCurrentIndex(max(0, self.order_box.findData(spec.matrix_order)))
        for dim, grid in spec.grids.items():
            if dim in self.grid_rows:
                self.grid_rows[dim].set_spec(grid)

    def show_message(self, text: str, error: bool = False) -> None:
        self.status.setText(text)
        self.status.setProperty("role", "error" if error else "muted")
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def load(self) -> None:
        try:
            session = build_session(self.spec())
        except (LoadError, ValueError) as exc:
            self.show_message(str(exc), error=True)
            return
        self.show_message("")
        self.loaded.emit(session)
