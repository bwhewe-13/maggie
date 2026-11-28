"""Application look: the platform's native Qt style, styled only where it
carries meaning (secondary text and error messages)."""

from __future__ import annotations

ERROR = "#b00020"

STYLESHEET = f"""
QLabel[role="muted"] {{ color: palette(placeholder-text); }}
QLabel[role="error"] {{ color: {ERROR}; }}
"""


def apply_theme(app) -> None:
    """Install MAGGIE's small stylesheet on a ``QApplication``."""
    app.setStyleSheet(STYLESHEET)
