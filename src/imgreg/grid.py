"""A square grid over the reference image, and mean stain intensity per tile.

The grid lives in **reference pixels**: tile ``(r, c)`` covers reference pixels
``[r * tile_px, (r + 1) * tile_px)`` in y (likewise x), clipped at the image
edge, with ``tile_px = tile_um / reference_px_um``. Every image is measured in
that frame: a moving image is resampled through its registration (the same
tile renderer the registered-image export uses), so tile ``(r, c)`` means the
same piece of tissue in every image.

Measurement runs on an *analysis grid* coarser than the reference pixels
(``analysis_um`` per pixel, about 1 um by default): analysis pixel ``o`` samples
reference pixel ``o * scale`` and is counted in the tile holding that pixel.
Only analysis pixels that land inside the moving image count, so a tile past the
edge of a moving section is averaged over its covered part (or left empty), not
over black fill.

Stains:

- Haematoxylin, Eosin, DAB: optical density (OD) from Ruifrok & Johnston colour
  deconvolution of an RGB image (skimage ``rgb2hed``). Higher = more stain.
- Red, Green, Blue: raw channel values of an RGB image.
- Any channel of a multichannel (fluorescence) image, by name: raw values.
"""

from __future__ import annotations

import csv
import math
import multiprocessing as mp
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from imgreg.export import _render_tile
from imgreg.nuclei import hed_od
from imgreg.registration import BRIGHTFIELD, pick_level, spatial_shape, tissue_mask

HAEMATOXYLIN = "Haematoxylin"
EOSIN = "Eosin"
DAB = "DAB"
RED = "Red"
GREEN = "Green"
BLUE = "Blue"
_HED = (HAEMATOXYLIN, EOSIN, DAB)
_RGB = (RED, GREEN, BLUE)
RGB_STAINS = _HED + _RGB

#: Default tile size and analysis resolution, microns.
DEFAULT_TILE_UM = 250.0
DEFAULT_ANALYSIS_UM = 1.0
#: Analysis pixels per side of one measurement block, and the smallest it is
#: cut down to so that every worker has several blocks.
_BLOCK = 1024
_MIN_BLOCK = 256
#: Analysis pixels (summed over images) below which threads beat starting
#: worker processes: about 8 s of single-core work.
_PROCESS_MIN_PIXELS = 64_000_000
#: Threads stop helping beyond this (dask scheduling holds the GIL).
_MAX_THREADS = 4
#: Thumbnail size the grid's tissue mask is computed at.
_TISSUE_LONG_SIDE = 2048

CSV_COLUMNS = ("tile_id", "row", "col", "y0_px", "x0_px", "y1_px", "x1_px",
               "y0_um", "x0_um", "y1_um", "x1_um", "tissue_fraction",
               "image", "stain", "unit", "mean_intensity", "n_pixels", "coverage")


# ─── Stains ──────────────────────────────────────────────────────────────────

def stain_options(src) -> list[str]:
    """What can be measured in *src*: colour-deconvolved stains + RGB, or its channels."""
    if src.rgb:
        return list(RGB_STAINS)
    return list(src.channel_names)


def default_stains(src, modality=BRIGHTFIELD) -> list[str]:
    """The stains ticked until the user says otherwise."""
    if src.rgb:
        return [HAEMATOXYLIN, EOSIN] if modality == BRIGHTFIELD else list(_RGB)
    return list(src.channel_names)


def stain_unit(stain) -> str:
    return "OD" if stain in _HED else "raw"


def _channel_index(src, stain) -> int:
    if src.rgb:
        return _RGB.index(stain)
    try:
        return list(src.channel_names).index(stain)
    except ValueError:
        raise ValueError(f"{src.name} has no channel {stain!r}") from None


def stain_planes(block, src, stains) -> dict[str, np.ndarray]:
    """Each stain of a rendered (Y, X), (Y, X, C) block as a 2-D float32 plane."""
    out = {}
    if src.rgb:
        if any(s in _HED for s in stains):
            od = hed_od(block)
            for i, s in enumerate(_HED):
                if s in stains:
                    out[s] = od[..., i]
        for s in stains:
            if s in _RGB:
                out[s] = block[..., _RGB.index(s)].astype(np.float32)
        return out
    for s in stains:
        if block.ndim == 2:
            out[s] = block.astype(np.float32)
        else:
            out[s] = block[..., _channel_index(src, s)].astype(np.float32)
    return out


# ─── Grid ────────────────────────────────────────────────────────────────────

@dataclass
class Grid:
    """A square grid over the reference image, and which tiles are measured."""

    tile_px: float
    n_rows: int
    n_cols: int
    ref_shape_yx: tuple[int, int]
    ref_px_um: float
    keep: np.ndarray
    tissue_fraction: np.ndarray

    @property
    def tile_um(self) -> float:
        return self.tile_px * self.ref_px_um

    @property
    def n_kept(self) -> int:
        return int(self.keep.sum())

    def bounds(self, r, c) -> tuple[int, int, int, int]:
        """``(y0, x0, y1, x1)`` in reference pixels, end-exclusive, clipped to the image."""
        h, w = self.ref_shape_yx
        return (min(_edge(r, self.tile_px), h), min(_edge(c, self.tile_px), w),
                min(_edge(r + 1, self.tile_px), h), min(_edge(c + 1, self.tile_px), w))

    def tile_id(self, r, c) -> str:
        return f"r{r}_c{c}"

    def kept_tiles(self):
        """``(row, col)`` of every measured tile, row-major."""
        return [(int(r), int(c)) for r, c in zip(*np.nonzero(self.keep))]


def _edge(i, tile_px) -> int:
    """First reference pixel of tile *i* (pixels belong to the tile holding them)."""
    return int(math.ceil(i * tile_px - 1e-9))


def _tile_of(pos, tile_px, n):
    """Tile index of reference pixel positions *pos* (consistent with :func:`_edge`)."""
    return np.minimum(np.floor(np.asarray(pos, dtype=np.float64) / tile_px + 1e-9)
                      .astype(np.int64), n - 1)


def make_grid(ref_shape_yx, ref_px_um, tile_um=DEFAULT_TILE_UM, tissue=None) -> Grid:
    """A grid of *tile_um* squares over the reference image.

    ``tissue`` is ``(mask, (dy, dx))`` from :func:`grid_tissue_mask`, or None to
    keep every tile. With a mask, a tile is kept if any of it is tissue, and
    ``tissue_fraction`` says how much.
    """
    if not ref_px_um or ref_px_um <= 0:
        raise ValueError("the grid needs the reference image's pixel size")
    if tile_um <= 0:
        raise ValueError("tile size must be positive")
    h, w = int(ref_shape_yx[0]), int(ref_shape_yx[1])
    tile_px = float(tile_um) / float(ref_px_um)
    # Exactly the tiles that hold at least one pixel (no empty sliver at the edge).
    n_rows = int(np.floor((h - 1) / tile_px + 1e-9)) + 1
    n_cols = int(np.floor((w - 1) / tile_px + 1e-9)) + 1
    grid = Grid(tile_px=tile_px, n_rows=n_rows, n_cols=n_cols, ref_shape_yx=(h, w),
                ref_px_um=float(ref_px_um), keep=np.ones((n_rows, n_cols), bool),
                tissue_fraction=np.ones((n_rows, n_cols)))
    if tissue is not None:
        mask, (dy, dx) = tissue
        grid.tissue_fraction = _mask_fraction(grid, np.asarray(mask) > 0, dy, dx)
        grid.keep = grid.tissue_fraction > 0
    return grid


def _mask_fraction(grid, mask, dy, dx) -> np.ndarray:
    """Fraction of each tile that is tissue, from a mask *dy*, *dx* times coarser."""
    mh, mw = mask.shape
    integral = np.zeros((mh + 1, mw + 1), np.float64)
    integral[1:, 1:] = mask.astype(np.float64).cumsum(0).cumsum(1)

    def span(a, b, d, n):
        lo = min(int(np.floor(a / d)), n - 1)
        return lo, max(int(np.ceil(b / d)), lo + 1)

    out = np.zeros((grid.n_rows, grid.n_cols))
    for r in range(grid.n_rows):
        for c in range(grid.n_cols):
            y0, x0, y1, x1 = grid.bounds(r, c)
            ya, yb = span(y0, y1, dy, mh)
            xa, xb = span(x0, x1, dx, mw)
            total = (yb - ya) * (xb - xa)
            inside = (integral[yb, xb] - integral[ya, xb] - integral[yb, xa]
                      + integral[ya, xa])
            out[r, c] = inside / total if total else 0.0
    return out


def grid_tissue_mask(src, modality):
    """Tissue mask of the reference on a thumbnail, every piece kept.

    Returns ``(mask, (dy, dx))``: mask pixel ``(i, j)`` covers reference pixels
    from ``(i * dy, j * dx)``. Unlike the coarse alignment's mask this keeps
    every section on the slide, not just the largest one.
    """
    i = pick_level(src.pyramid, _TISSUE_LONG_SIDE, src.channel_axis)
    level = src.pyramid[i]
    mask = tissue_mask(np.asarray(level), modality, src.channel_axis, outline=False)
    lh, lw = spatial_shape(level, src.channel_axis)
    h, w = src.shape_yx
    return mask, (h / lh, w / lw)


# ─── Measurement ─────────────────────────────────────────────────────────────

@dataclass
class TileMeasurement:
    """Per-tile sums for one image: every array is (n_rows * n_cols,)."""

    name: str
    sums: dict
    counts: np.ndarray
    totals: np.ndarray

    def mean(self, stain) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.counts > 0, self.sums[stain] / np.maximum(self.counts, 1),
                            np.nan)


def analysis_scale(grid: Grid, analysis_um) -> float:
    """Reference pixels per analysis pixel (at least 1)."""
    if not analysis_um or analysis_um <= 0:
        return 1.0
    return max(1.0, float(analysis_um) / grid.ref_px_um)


def available_cpus() -> int:
    """CPUs this process may run on."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:          # not Linux
        return os.cpu_count() or 1


def _tiles_along(start, n, s, tile_px, n_tiles):
    """Tiles met by analysis pixels ``start .. start + n`` along one axis.

    Returns ``(tiles, offsets)``: the distinct tile indices, increasing, and
    where each one's run of analysis pixels starts (for ``np.add.reduceat``).
    """
    t = _tile_of(np.arange(start, start + n) * s, tile_px, n_tiles)
    offsets = np.r_[0, np.nonzero(np.diff(t))[0] + 1]
    return t[offsets], offsets


def _measure_block(src, combined, stains, grid: Grid, s, block):
    """Per-tile pixel counts and stain sums for one analysis block of one image.

    Returns ``(rows, cols, counts, sums)`` (tile rows and columns met by the
    block, a (rows, cols) count array and a ``{stain: (rows, cols) sums}`` dict),
    or None if no kept, covered pixel is in the block.
    """
    oy, ox, th, tw = block
    rows, roff = _tiles_along(oy, th, s, grid.tile_px, grid.n_rows)
    cols, coff = _tiles_along(ox, tw, s, grid.tile_px, grid.n_cols)
    tr = _tile_of(np.arange(oy, oy + th) * s, grid.tile_px, grid.n_rows)
    tc = _tile_of(np.arange(ox, ox + tw) * s, grid.tile_px, grid.n_cols)
    # Raw moving position of each analysis pixel: inside the image, in a kept tile?
    inv = np.linalg.inv(combined)
    mh, mw = src.shape_yx
    gy = (np.arange(oy, oy + th, dtype=np.float64) * s)[:, None]
    gx = (np.arange(ox, ox + tw, dtype=np.float64) * s)[None, :]
    my = inv[0, 0] * gy + inv[0, 1] * gx + inv[0, 2]
    mx = inv[1, 0] * gy + inv[1, 1] * gx + inv[1, 2]
    valid = ((my > -0.5) & (my < mh - 0.5) & (mx > -0.5) & (mx < mw - 0.5)
             & grid.keep[tr[:, None], tc[None, :]])
    if not valid.any():
        return None
    planes = _render_planes(src, combined, s, oy, ox, th, tw, stains)

    def per_tile(a):
        return np.add.reduceat(np.add.reduceat(a, roff, axis=0, dtype=np.float64),
                               coff, axis=1)

    counts = np.rint(per_tile(valid.astype(np.float32))).astype(np.int64)
    sums = {st: per_tile(np.where(valid, p, np.float32(0))) for st, p in planes.items()}
    return rows, cols, counts, sums


def _render_planes(src, combined, s, oy, ox, th, tw, stains):
    """One analysis block of *src* in the reference frame, as stain planes."""
    if src.channel_axis == 0:
        # Channel-first: render only the channels asked for, one plane each.
        return {st: _render_tile(src, combined, s, oy, ox, th, tw,
                                 plane=_channel_index(src, st)).astype(np.float32)
                for st in stains}
    block = _render_tile(src, combined, s, oy, ox, th, tw)
    return stain_planes(block, src, stains)


# Worker-process state, set by _worker_init in each process of the pool.
_WORKER: dict = {}


def _worker_init(grid, s, specs):
    """Process-pool initializer: one dask thread per process, images opened lazily."""
    import dask

    dask.config.set(scheduler="synchronous")
    _WORKER.update(grid=grid, s=s, specs=specs, sources={})


def _worker_block(job, block):
    """Measure one block in a worker process, opening the image on first use.

    Open files and their dask graphs do not pickle reliably, so each worker
    opens its own copy from the path, as napari's own readers do.
    """
    from imgreg.io import open_image

    path, scene, combined, stains = _WORKER["specs"][job]
    src = _WORKER["sources"].get(job)
    if src is None:
        src = _WORKER["sources"][job] = open_image(path, scene=scene)
    return job, block, _measure_block(src, combined, stains, _WORKER["grid"], _WORKER["s"],
                                      block)


def _blocks(grid, s, ah, aw, size):
    """Analysis blocks of *size* that touch at least one kept tile."""
    out = []
    for oy in range(0, ah, size):
        th = min(size, ah - oy)
        rows, _ = _tiles_along(oy, th, s, grid.tile_px, grid.n_rows)
        for ox in range(0, aw, size):
            tw = min(size, aw - ox)
            cols, _ = _tiles_along(ox, tw, s, grid.tile_px, grid.n_cols)
            if grid.keep[np.ix_(rows, cols)].any():
                out.append((oy, ox, th, tw))
    return out


def plan_blocks(grid, s, ah, aw, workers, n_images=1):
    """Blocks small enough that every worker has several to do (down to _MIN_BLOCK)."""
    size = _BLOCK
    blocks = _blocks(grid, s, ah, aw, size)
    while size > _MIN_BLOCK and len(blocks) * n_images < 4 * workers:
        size //= 2
        blocks = _blocks(grid, s, ah, aw, size)
    return blocks


def measure_grid(grid: Grid, images, analysis_um=DEFAULT_ANALYSIS_UM, progress=None,
                 workers=None, processes=None) -> list[TileMeasurement]:
    """Sum each stain over the kept tiles of every image, on all CPUs.

    ``images`` is a list of ``(name, src, combined_yx, stains)``: *combined_yx*
    maps raw *src* pixels to reference pixels (``np.eye(3)`` for the reference
    itself). ``progress(done_blocks, total_blocks)`` is called as blocks finish.

    ``workers`` defaults to every available CPU. The blocks of all images run on
    one pool of **processes** (spawned, never forked, so this is safe inside a
    Qt app), each re-opening the image files from their paths: threads do not
    scale here, because dask's per-read scheduling holds the GIL. ``processes``
    None chooses automatically: processes when every image is a file on disk
    and there is enough work to repay the workers' start-up (else up to
    ``_MAX_THREADS`` threads). If the process pool breaks (e.g. a script without
    an ``if __name__ == "__main__":`` guard), it falls back to threads with a
    warning.
    """
    workers = max(1, int(workers or available_cpus()))
    s = analysis_scale(grid, analysis_um)
    h, w = grid.ref_shape_yx
    ah, aw = int(math.ceil(h / s)), int(math.ceil(w / s))
    tr_all = _tile_of(np.arange(ah) * s, grid.tile_px, grid.n_rows)
    tc_all = _tile_of(np.arange(aw) * s, grid.tile_px, grid.n_cols)
    totals = np.outer(np.bincount(tr_all, minlength=grid.n_rows),
                      np.bincount(tc_all, minlength=grid.n_cols)).astype(np.int64)

    jobs = [(name, src, np.asarray(m, dtype=np.float64), list(stains))
            for name, src, m, stains in images if stains]
    reopenable = all(Path(src.path).is_file() for _, src, _, _ in jobs)
    if processes is None:
        # Spawning workers costs ~1.5 s of imports each: only worth it for real work.
        work = sum(th * tw for _, _, th, tw in _blocks(grid, s, ah, aw, _BLOCK)) * len(jobs)
        processes = workers > 1 and reopenable and work >= _PROCESS_MIN_PIXELS
    elif processes and not reopenable:
        raise ValueError("measuring in processes needs every image to be a file on disk")

    if processes:
        try:
            counts, sums = _run_pool(grid, s, ah, aw, jobs, workers, True, progress)
        except BrokenProcessPool as exc:
            # Typically a script that starts work at import time, without the
            # ``if __name__ == "__main__":`` guard that spawned workers need.
            warnings.warn(f"process pool failed ({exc}); measuring with threads instead",
                          RuntimeWarning, stacklevel=2)
            processes = False
    if not processes:
        counts, sums = _run_pool(grid, s, ah, aw, jobs, min(workers, _MAX_THREADS), False,
                                 progress)

    return [TileMeasurement(name=name, sums={st: v.ravel() for st, v in sums[j].items()},
                            counts=counts[j].ravel(), totals=totals.ravel())
            for j, (name, _, _, _) in enumerate(jobs)]


def _run_pool(grid, s, ah, aw, jobs, workers, processes, progress):
    """Measure every (image, block) task on a process or thread pool; per-image sums."""
    counts = [np.zeros((grid.n_rows, grid.n_cols), np.int64) for _ in jobs]
    sums = [{st: np.zeros((grid.n_rows, grid.n_cols)) for st in stains}
            for _, _, _, stains in jobs]
    blocks = plan_blocks(grid, s, ah, aw, workers, max(1, len(jobs)))
    # Interleave images so the pool never drains between them.
    tasks = [(j, b) for b in blocks for j in range(len(jobs))]
    if not tasks:
        return counts, sums
    n = min(workers, len(tasks))
    if processes:
        specs = [(src.path, src.scene, m, stains) for _, src, m, stains in jobs]
        pool = ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"),
                                   initializer=_worker_init, initargs=(grid, s, specs))
        submit = lambda j, b: pool.submit(_worker_block, j, b)  # noqa: E731
    else:
        pool = ThreadPoolExecutor(max_workers=n)

        def one(j, b):
            _, src, m, stains = jobs[j]
            return j, b, _measure_block(src, m, stains, grid, s, b)

        submit = lambda j, b: pool.submit(one, j, b)  # noqa: E731
    try:
        futures = [submit(j, b) for j, b in tasks]
        for done, fut in enumerate(as_completed(futures), 1):
            j, _, res = fut.result()
            if res is not None:
                rows, cols, c, sm = res
                idx = np.ix_(rows, cols)
                counts[j][idx] += c
                for st, v in sm.items():
                    sums[j][st][idx] += v
            if progress is not None:
                progress(done, len(tasks))
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return counts, sums


# ─── Heat map ────────────────────────────────────────────────────────────────

def tile_values(grid: Grid, measurement: TileMeasurement, stain) -> np.ndarray:
    """Per-tile means as a (n_rows, n_cols) array; NaN where not measured or empty."""
    values = measurement.mean(stain).reshape(grid.n_rows, grid.n_cols).astype(np.float64)
    values[~grid.keep] = np.nan
    return values


def value_limits(values, lo_pct=1.0, hi_pct=99.0) -> tuple[float, float]:
    """Robust colour limits (percentiles of the finite values); (0, 1) if there are none."""
    finite = np.asarray(values)[np.isfinite(values)]
    if not finite.size:
        return 0.0, 1.0
    lo, hi = (float(v) for v in np.percentile(finite, (lo_pct, hi_pct)))
    if hi <= lo:
        hi = lo + (abs(lo) * 1e-6 or 1e-6)
    return lo, hi


def heatmap_rgba(values, colormap, limits=None, alpha=0.75) -> np.ndarray:
    """Colour per-tile values: (rows, cols, 4) float32 RGBA, NaN tiles transparent.

    ``colormap`` maps an array of 0-1 values to (N, 4) RGBA (a napari Colormap's
    ``map``).
    """
    values = np.asarray(values, dtype=np.float64)
    lo, hi = limits or value_limits(values)
    norm = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    finite = np.isfinite(values)
    rgba = np.zeros(values.shape + (4,), np.float32)
    if finite.any():
        rgba[finite] = np.asarray(colormap(norm[finite]), dtype=np.float32)[:, :4]
        rgba[finite, 3] = alpha
    return rgba


# ─── CSV ─────────────────────────────────────────────────────────────────────

def csv_rows(grid: Grid, measurements: list[TileMeasurement]):
    """Long-format rows: one per kept tile x image x stain."""
    px = grid.ref_px_um
    tiles = grid.kept_tiles()
    for m in measurements:
        for stain in m.sums:
            means = m.mean(stain)
            for r, c in tiles:
                i = r * grid.n_cols + c
                y0, x0, y1, x1 = grid.bounds(r, c)
                mean = means[i]
                yield {
                    "tile_id": grid.tile_id(r, c), "row": r, "col": c,
                    "y0_px": y0, "x0_px": x0, "y1_px": y1, "x1_px": x1,
                    "y0_um": round(y0 * px, 4), "x0_um": round(x0 * px, 4),
                    "y1_um": round(y1 * px, 4), "x1_um": round(x1 * px, 4),
                    "tissue_fraction": round(float(grid.tissue_fraction[r, c]), 6),
                    "image": m.name, "stain": stain, "unit": stain_unit(stain),
                    "mean_intensity": "" if not np.isfinite(mean) else f"{mean:.6g}",
                    "n_pixels": int(m.counts[i]),
                    "coverage": round(float(m.counts[i] / max(m.totals[i], 1)), 6),
                }


def write_csv(path, grid: Grid, measurements: list[TileMeasurement]) -> int:
    """Write the long-format CSV; returns the number of data rows."""
    n = 0
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in csv_rows(grid, measurements):
            writer.writerow(row)
            n += 1
    return n
