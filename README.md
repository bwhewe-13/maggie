# MAGGIE
Mesh-Agnostic Graphics for Group-wise Iteration and Evolution

A PySide6 application for loading and visualizing neutron flux data.

> **Status:** being rewritten on the `rewrite-loaders` branch. Static
> viewing of ants, discrete1 and NeutronDiffusion output is in place; live
> viewing of running solvers comes next. See [Roadmap](#roadmap).

## Roadmap

1. **ants, discrete1, NeutronDiffusion - static.** Load screen, viewer tabs
   for flux and scattering/fission rate densities. *(this branch)*
2. **ants, discrete1, NeutronDiffusion - live.** Watch a running solver and
   update the plots as time steps / iterations arrive.
3. **Other transport codes.** MC/DC, OpenMC, OpenMOC and OpenSN readers are
   kept on the `other-transport-codes` branch (one commit on top of this
   one) and will be brought back once steps 1-2 are settled.

## Using the app

`maggie` opens the **load screen**:

- **Problem** - 1D, 2D or 3D.
- **Flux files** - one or more; several files are separate runs, overlaid on
  1-D plots. Bare arrays (ants, discrete1, NeutronDiffusion `np.save`) need an
  axis order, e.g. `time, x, group`; the list suggests each code's layouts.
- **Cross sections** (optional) - scattering, fission and a material map
  (ants' `medium_map`). Picking an ants-style `.npz` for one fills the others
  from the same file. Matrices are `sigma[to, from]` unless set otherwise.
- **Discretizations** - energy, x/y/z and time grids: from the flux file,
  uniform (space and time), or loaded from a file (edges or centres).

**Load** opens the **viewer**, with tabs for flux, scattering rate density
and fission rate density (`R_g = Sigma_g phi_g`, a `[to, from]` matrix summed
over `to`). Each tab picks the dataset, group (or the sum), time step, a
spatial or energy-spectrum view, and for 3-D the plane and slice. File > Load
new data goes back to the load screen with the same choices.

Everything on the load screen can be given on the command line:

```bash
maggie flux.npy --dim 1 --axes "time,x,group" \
       --scatter xs.npz:xs_scatter --fission xs.npz:xs_fission --map xs.npz:medium_map \
       --x-grid edges_x.npy --energy-grid edges_g.npy --view   # --view skips the load screen
maggie info result.npz           # what MAGGIE finds in a file
```

## Supported files

| Source | Files | What MAGGIE gets |
|---|---|---|
| ants, discrete1 | bare `.npy`/`.npz` (`np.save(flux)`, `np.savez(flux=..., keff=...)`) | axes from a per-code `preset=` or `dims=`; scalars become attributes, `edges_*` arrays become coords |
| NeutronDiffusion | `.npz` from `ndiffusion.save_result`, or a bare `np.save(flux)` | `(x\|cell, group)`; 2-D split to `(x, y, group)` given edges |
| MAGGIE schema | `.npz`, `.h5` written by `maggie.io.write_flux` / `save` | named dims, edges, std, mesh, attrs |
| any other code | bare `.npy`/`.npz`/`.csv`/`.txt`/`.h5` | axes from `dims=` |

The reader is picked from the file contents, not only the extension.

```python
import maggie.io as mio

flux = mio.load("flux.npy", preset="ants", layout="1D time-dependent")  # -> Field
flux.dims                                    # ('time', 'x', 'group')
flux.isel(time=-1).sum("group")              # reductions keep coords

mio.load("flux.npy", dims="T x I x G")       # same, naming the axes directly
mio.entries("result.npz")                    # what is in a file (no data read)
mio.load("result.npz", "flux", edges_x=ex, edges_y=ey)  # NeutronDiffusion 2-D
```

From the command line, `maggie info FILE [KEY]` shows which readers
recognise a file, what it holds, and a summary of the loaded field.

### Writing MAGGIE files from a solver

```python
from maggie.io import write_flux

write_flux("slab.h5", flux, dims=("time", "x", "group"),
           x=edges_x, group=edges_g, time=times,
           attrs={"code": "ants", "keff": keff})
```

Coords are bin edges (length n+1) or centres (length n). Dim names:
`x y z r theta phi cell region group group_out time angle moment mu azi polar`
(`I`, `G`, `T` and other short forms are accepted).

## Download

Prebuilt executables for Windows, macOS, and Linux are attached to each
[GitHub Release](https://github.com/bwhewe-13/maggie/releases) (no Python
install needed). Releases are built automatically when a `v*` tag is pushed;
bump `version` in `pyproject.toml` to match when tagging.

- **Windows**: unzip and run `maggie.exe`. SmartScreen may warn because the
  exe is unsigned — click "More info" → "Run anyway".
- **macOS**: unzip and open `maggie.app`. The app is unsigned, so Gatekeeper
  blocks the first launch — right-click → Open, or run
  `xattr -dr com.apple.quarantine maggie.app`. Pick the `arm64` zip for
  Apple Silicon or `x64` for Intel.
- **Linux**: untar and run `./maggie`.

The single-file executables self-extract on launch, so the first start takes a
few seconds.

## Install

```bash
pip install -e .            # runtime deps (PySide6, matplotlib, numpy, h5py)
pip install -e ".[dev]"     # plus pytest, pytest-qt
```

## Run

```bash
maggie              # installed console script (after pip install -e .)
python -m maggie    # run as a module
```

## Layout

```
src/maggie/
  core/dims.py        canonical dimension names + aliases
  core/field.py       Field - named-dim array + coords, std, mesh, attrs (no Qt)
  core/mesh.py        UnstructuredMesh (CSR cells)
  core/xs.py          cross sections -> reaction rate densities
  core/session.py     LoadSpec (load-screen choices) -> Session (datasets + rates)
  core/views.py       field -> what one plot shows (group/time/slice selection)
  io/base.py          Reader interface, registry, detect/entries/load
  io/schema.py        MAGGIE file schema: reader + save/write_flux
  io/presets.py       axis layouts for bare arrays from ants/discrete1/ndiffusion
  io/readers/         arrays (bare files + presets), ndiffusion
  gui/load_window.py  screen 1: files, cross sections, discretizations
  gui/viewer_window.py screen 2: one tab per quantity
  gui/field_view.py   controls + matplotlib plot used by each tab
  app.py              command line, window controller (main())
```

## Extending

- **New file format**: subclass `maggie.io.Reader` in `io/readers/`, decorate
  it with `@register`, and import it in `io/readers/__init__.py`. Implement
  `sniff` (0-100 confidence), `entries` (metadata only), and `read` (-> `Field`).
- **New bare-array code**: add its layouts to `PRESETS` in `io/presets.py`.

## Test

```bash
pytest          # model + reader tests run headless (no display)
```
