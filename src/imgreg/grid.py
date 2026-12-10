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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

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
#: Analysis pixels per side of one measurement block.
_BLOCK = 1024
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


def measure_grid(grid: Grid, images, analysis_um=DEFAULT_ANALYSIS_UM, progress=None,
                 workers=4) -> list[TileMeasurement]:
    """Sum each stain over the kept tiles of every image.

    ``images`` is a list of ``(name, src, combined_yx, stains)``: *combined_yx*
    maps raw *src* pixels to reference pixels (``np.eye(3)`` for the reference
    itself). ``progress(done_blocks, total_blocks)`` is called as blocks finish.
    """
    s = analysis_scale(grid, analysis_um)
    h, w = grid.ref_shape_yx
    ah, aw = int(math.ceil(h / s)), int(math.ceil(w / s))
    n_tiles = grid.n_rows * grid.n_cols
    keep_flat = grid.keep.ravel()
    # Tile row / column of every analysis row / column.
    tr_all = _tile_of(np.arange(ah) * s, grid.tile_px, grid.n_rows)
    tc_all = _tile_of(np.arange(aw) * s, grid.tile_px, grid.n_cols)
    totals = np.outer(np.bincount(tr_all, minlength=grid.n_rows),
                      np.bincount(tc_all, minlength=grid.n_cols)).ravel().astype(np.int64)

    blocks = []
    for oy in range(0, ah, _BLOCK):
        for ox in range(0, aw, _BLOCK):
            th, tw = min(_BLOCK, ah - oy), min(_BLOCK, aw - ox)
            rows = np.unique(tr_all[oy:oy + th])
            cols = np.unique(tc_all[ox:ox + tw])
            if grid.keep[np.ix_(rows, cols)].any():
                blocks.append((oy, ox, th, tw))

    jobs = [(name, src, np.asarray(m, dtype=np.float64), list(stains))
            for name, src, m, stains in images if stains]
    total = len(blocks) * len(jobs)
    done = [0]
    out = []
    for name, src, combined, stains in jobs:
        inv = np.linalg.inv(combined)
        mh, mw = src.shape_yx

        def one(block, src=src, combined=combined, inv=inv, stains=stains, mh=mh, mw=mw):
            oy, ox, th, tw = block
            tid = (tr_all[oy:oy + th, None] * grid.n_cols + tc_all[None, ox:ox + tw])
            # Raw moving position of each analysis pixel: inside the image?
            gy = (np.arange(oy, oy + th, dtype=np.float64) * s)[:, None]
            gx = (np.arange(ox, ox + tw, dtype=np.float64) * s)[None, :]
            my = inv[0, 0] * gy + inv[0, 1] * gx + inv[0, 2]
            mx = inv[1, 0] * gy + inv[1, 1] * gx + inv[1, 2]
            valid = ((my > -0.5) & (my < mh - 0.5) & (mx > -0.5) & (mx < mw - 0.5)
                     & keep_flat[tid])
            if not valid.any():
                return None
            planes = _render_planes(src, combined, s, oy, ox, th, tw, stains)
            ids = tid[valid]
            counts = np.bincount(ids, minlength=n_tiles)
            sums = {st: np.bincount(ids, weights=p[valid], minlength=n_tiles)
                    for st, p in planes.items()}
            return counts, sums

        counts = np.zeros(n_tiles, np.int64)
        sums = {st: np.zeros(n_tiles) for st in stains}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(one, blocks):
                done[0] += 1
                if progress is not None:
                    progress(done[0], total)
                if res is None:
                    continue
                counts += res[0]
                for st, v in res[1].items():
                    sums[st] += v
        out.append(TileMeasurement(name=name, sums=sums, counts=counts, totals=totals))
    return out


def _render_planes(src, combined, s, oy, ox, th, tw, stains):
    """One analysis block of *src* in the reference frame, as stain planes."""
    if src.channel_axis == 0:
        # Channel-first: render only the channels asked for, one plane each.
        return {st: _render_tile(src, combined, s, oy, ox, th, tw,
                                 plane=_channel_index(src, st)).astype(np.float32)
                for st in stains}
    block = _render_tile(src, combined, s, oy, ox, th, tw)
    return stain_planes(block, src, stains)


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
