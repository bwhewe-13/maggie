"""Screen 2: one tab per quantity (flux, scattering and fission rate densities)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QLabel, QMainWindow, QTabWidget

from maggie.constants import APP_NAME
from maggie.core.session import QUANTITIES, Session
from maggie.gui.field_view import FieldView

MISSING = {
    "scatter": "No scattering cross section was loaded.",
    "fission": "No fission cross section was loaded.",
}


class ViewerWindow(QMainWindow):
    reload_requested = Signal(object)  # LoadSpec to start the load screen from

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        labels = ", ".join(d.label for d in session.datasets)
        self.setWindowTitle(f"{APP_NAME} - {labels}")
        self.resize(1150, 820)

        self.tabs = QTabWidget()
        self.views = {}
        for key, title in QUANTITIES:
            fields = session.fields(key)
            if fields:
                view = FieldView(fields, title)
                self.views[key] = view
                self.tabs.addTab(view, title)
            else:
                text = QLabel(f"{MISSING[key]}\nUse File > Load new data to add one.")
                text.setAlignment(Qt.AlignmentFlag.AlignCenter)
                text.setProperty("role", "muted")
                self.tabs.addTab(text, title)
        self.setCentralWidget(self.tabs)

        menu = self.menuBar().addMenu("&File")
        reload_action = QAction("&Load new data...", self)
        reload_action.setShortcut(QKeySequence.StandardKey.Open)
        reload_action.triggered.connect(lambda: self.reload_requested.emit(session.spec))
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        menu.addAction(reload_action)
        menu.addAction(quit_action)

        summary = "   ".join(f"{d.label}: {d.flux.describe()}" for d in session.datasets)
        self.statusBar().showMessage(summary)
