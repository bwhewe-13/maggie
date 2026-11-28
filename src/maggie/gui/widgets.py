"""Small reusable widgets: an array-file picker and a labelled slider."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QSlider, QVBoxLayout, QWidget,
)

import maggie.io as mio
from maggie.core.session import ArraySource

ARRAY_FILTER = "Array data (*.npy *.npz *.csv *.txt *.dat *.h5 *.hdf5);;All files (*)"


def _pick_hint(keys: Sequence[str], hints: Sequence[str]) -> Optional[str]:
    for hint in hints:
        for key in keys:
            if hint in key.lower():
                return key
    return None


class ArrayPicker(QWidget):
    """Path + Browse/Clear, plus an array chooser when the file holds several.

    ``hints`` are substrings used to pre-select the array in a container
    (e.g. ``("scatter",)`` picks ``xs_scatter`` from an ants ``.npz``).
    """

    changed = Signal()

    def __init__(self, hints: Sequence[str] = (), placeholder: str = "No file",
                 parent=None):
        super().__init__(parent)
        self.hints = tuple(hints)
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText(placeholder)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(self.clear)
        self.key_combo = QComboBox()
        self.key_combo.setVisible(False)
        self.key_combo.currentIndexChanged.connect(lambda _: self.changed.emit())

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.path_edit, stretch=1)
        row.addWidget(browse)
        row.addWidget(self.clear_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(row)
        layout.addWidget(self.key_combo)
        self._path = ""

    # -- state -------------------------------------------------------------- #
    def source(self) -> Optional[ArraySource]:
        if not self._path:
            return None
        key = self.key_combo.currentData() if self.key_combo.count() else None
        return ArraySource(self._path, key or None)

    def keys(self):
        return [self.key_combo.itemData(i) for i in range(self.key_combo.count())]

    def set_path(self, path: str, key: Optional[str] = None) -> None:
        """Show ``path``; list its arrays if it is a container. Raises on an
        unreadable file."""
        entries = mio.entries(path, "array")
        self._path = str(path)
        self.path_edit.setText(Path(path).name)
        self.path_edit.setToolTip(str(path))
        self.key_combo.blockSignals(True)
        self.key_combo.clear()
        if len(entries) > 1 or (entries and entries[0].key):
            for e in entries:
                self.key_combo.addItem(e.describe(), e.key)
            chosen = key or _pick_hint([e.key for e in entries], self.hints)
            if chosen is not None:
                self.key_combo.setCurrentIndex(max(0, self.keys().index(chosen)))
        self.key_combo.setVisible(self.key_combo.count() > 1)
        self.key_combo.blockSignals(False)
        self.changed.emit()

    def set_key(self, key: str) -> None:
        if key in self.keys():
            self.key_combo.setCurrentIndex(self.keys().index(key))

    def clear(self) -> None:
        self._path = ""
        self.path_edit.clear()
        self.path_edit.setToolTip("")
        self.key_combo.clear()
        self.key_combo.setVisible(False)
        self.changed.emit()

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a file", "", ARRAY_FILTER)
        if path:
            try:
                self.set_path(path)
            except (ValueError, OSError) as exc:
                self.path_edit.setText("")
                self.path_edit.setPlaceholderText(f"Could not read: {exc}")


class DimSlider(QWidget):
    """``label  [====o====]  value text`` over the indices ``0..n-1``."""

    valueChanged = Signal(int)

    def __init__(self, label: str, n: int, parent=None):
        super().__init__(parent)
        self.name = QLabel(label)
        self.name.setMinimumWidth(70)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, max(0, n - 1))
        self.text = QLabel("")
        self.text.setProperty("role", "muted")
        self.text.setMinimumWidth(160)
        self.slider.valueChanged.connect(self.valueChanged.emit)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.name)
        layout.addWidget(self.slider, stretch=1)
        layout.addWidget(self.text)

    def value(self) -> int:
        return self.slider.value()

    def setValue(self, v: int) -> None:
        self.slider.setValue(v)

    def setText(self, text: str) -> None:
        self.text.setText(text)
