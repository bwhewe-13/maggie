"""Command-line entry point.

    maggie                                   open the load screen
    maggie flux.npy --dim 1 --axes "time,x,group" --scatter xs.npz --view
                                             fill in the load screen (and,
                                             with --view, go straight to plots)
    maggie info FILE [KEY]                   print what MAGGIE finds in FILE

File arguments may name an array inside a container as ``FILE:KEY``, e.g.
``--scatter c5g7.npz:xs_scatter``.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

from maggie.core.session import ArraySource, FluxSource, GridSpec, LoadSpec
from maggie.core.xs import FROM_TO, TO_FROM


def _source(text: Optional[str]) -> Optional[ArraySource]:
    if not text:
        return None
    if os.path.exists(text) or ":" not in text:
        return ArraySource(text)
    path, key = text.rsplit(":", 1)
    return ArraySource(path, key or None)


# --------------------------------------------------------------------------- #
# maggie info
# --------------------------------------------------------------------------- #
def info(argv) -> int:
    parser = argparse.ArgumentParser(prog="maggie info",
                                     description="Print what MAGGIE finds in a file.")
    parser.add_argument("file")
    parser.add_argument("key", nargs="?")
    parser.add_argument("--reader")
    parser.add_argument("--preset", help="bare-array preset: ants, discrete1, ndiffusion")
    parser.add_argument("--layout", help="preset layout, e.g. '1D time-dependent'")
    parser.add_argument("--dims", help="axis names, e.g. 'time,x,group'")
    args = parser.parse_args(argv)

    import maggie.io as mio

    try:
        found = mio.detect(args.file)
        if not found:
            print(f"No reader recognises {args.file}")
            return 1
        print("Readers:")
        for rdr, score in found:
            print(f"  {rdr.name:<12} {rdr.label:<28} confidence {score}")
        chosen = args.reader or found[0][0].name
        print(f"\nEntries ({chosen}):")
        for entry in mio.entries(args.file, chosen):
            print(f"  {entry.key!r:<40} {entry.describe()}")
        options = {k: v for k, v in (("preset", args.preset), ("layout", args.layout),
                                     ("dims", args.dims)) if v}
        field = mio.load(args.file, args.key, reader=chosen, **options)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"\nLoaded {field!r}")
    for dim in field.dims:
        kind = "edges" if field.edges(dim) is not None else (
            "centres" if dim in field.coords else "index only")
        c = field.centers(dim)
        print(f"  {dim:<10} n={field.size(dim):<6} {kind:<10} [{c.min():.4g} .. {c.max():.4g}]")
    print(f"  values     [{field.values.min():.4g} .. {field.values.max():.4g}]")
    for k, v in field.attrs.items():
        print(f"  attr {k} = {v}")
    return 0


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #
def parse_gui_args(argv) -> tuple[LoadSpec, bool]:
    parser = argparse.ArgumentParser(
        prog="maggie", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flux", nargs="*", help="flux file(s), each FILE or FILE:KEY")
    parser.add_argument("--dim", type=int, choices=(1, 2, 3), default=1,
                        help="spatial dimension (default 1)")
    parser.add_argument("--axes", help="axis order of bare flux arrays, e.g. 'time,x,group'")
    parser.add_argument("--scatter", help="scattering cross section FILE[:KEY]")
    parser.add_argument("--fission", help="fission cross section FILE[:KEY]")
    parser.add_argument("--map", help="material map FILE[:KEY]")
    parser.add_argument("--order", choices=(TO_FROM, FROM_TO), default=TO_FROM,
                        help="cross-section matrix index order (default to_from)")
    for dim in ("energy", "x", "y", "z", "time"):
        parser.add_argument(f"--{dim}-grid", help=f"{dim} edges or centres FILE[:KEY]")
    parser.add_argument("--view", action="store_true",
                        help="skip the load screen and open the plots directly")
    args = parser.parse_args(argv)

    from maggie.core import dims as D

    axes = D.parse(args.axes) if args.axes else None
    fluxes = []
    for text in args.flux:
        src = _source(text)
        fluxes.append(FluxSource(src.path, src.key, dims=axes))
    grids = {}
    for name, dim in (("energy", D.GROUP), ("x", D.X), ("y", D.Y), ("z", D.Z), ("time", D.TIME)):
        source = _source(getattr(args, f"{name}_grid"))
        if source is not None:
            grids[dim] = GridSpec("file", source=source)
    spec = LoadSpec(dimension=args.dim, fluxes=fluxes, scatter=_source(args.scatter),
                    fission=_source(args.fission), material_map=_source(args.map),
                    matrix_order=args.order, grids=grids)
    return spec, args.view


class Controller:
    """Shows the load screen, then the viewer; File > Load new data goes back."""

    def __init__(self):
        self.load_window = None
        self.viewer = None

    def show_load(self, spec=None, message: Optional[str] = None) -> None:
        from maggie.gui.load_window import LoadWindow

        window = LoadWindow(spec)
        window.loaded.connect(self.show_viewer)
        if message:
            window.show_message(message, error=True)
        window.show()
        if self.load_window is not None:
            self.load_window.close()
        self.load_window = window

    def show_viewer(self, session) -> None:
        from maggie.gui.viewer_window import ViewerWindow

        viewer = ViewerWindow(session)
        viewer.reload_requested.connect(self.show_load)
        viewer.show()
        if self.viewer is not None:
            self.viewer.close()
        self.viewer = viewer
        if self.load_window is not None:
            self.load_window.close()
            self.load_window = None


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["info"]:
        return info(argv[1:])

    try:
        spec, go = parse_gui_args(argv)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Import Qt lazily so `maggie info` and `--help` need no display.
    import maggie.gui  # noqa: F401  (pins matplotlib to PySide6)
    from PySide6.QtWidgets import QApplication

    from maggie.core.session import LoadError, build_session
    from maggie.gui.theme import apply_theme

    app = QApplication.instance() or QApplication(sys.argv[:1])
    apply_theme(app)
    controller = Controller()
    app._maggie_controller = controller  # keep alive for the event loop

    session, message = None, None
    if go and spec.fluxes:
        try:
            session = build_session(spec)
        except LoadError as exc:
            message = str(exc)
    if session is not None:
        controller.show_viewer(session)
    else:
        try:
            controller.show_load(spec, message)
        except (ValueError, OSError) as exc:  # a command-line file that cannot be read
            controller.show_load(None, str(exc))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
