"""Command line without a display: `maggie info`."""

import numpy as np

from maggie import app


def test_info_needs_no_display(tmp_path, capsys):
    np.save(tmp_path / "flux.npy", np.ones((4, 2)))
    assert app.main(["info", str(tmp_path / "flux.npy"), "--preset", "ants"]) == 0
    assert "x=4 x group=2" in capsys.readouterr().out
