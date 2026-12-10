"""The tile grid, per-tile stain means and the long-format CSV."""

from __future__ import annotations

import csv

import cv2
import numpy as np
import pytest

from imgreg.grid import (
    CSV_COLUMNS, DAB, EOSIN, HAEMATOXYLIN, RED, analysis_scale, default_stains, grid_tissue_mask,
    make_grid, measure_grid, stain_options, write_csv,
)
from imgreg.io import ImageSource
from imgreg.registration import BRIGHTFIELD, FLUORESCENCE, to_xy


def _src(arr, channel_axis=None, names=None, rgb=False, px=0.5, name="img.tif"):
    n = 1 if channel_axis is None else arr.shape[channel_axis]
    return ImageSource(path=name, pyramid=[arr], channel_axis=channel_axis,
                       channel_names=names or [f"C{i}" for i in range(n)], rgb=rgb,
                       pixel_size_um=px)


def _similarity_yx(scale, deg, ty, tx):
    t = np.radians(deg)
    m = np.eye(3)
    m[:2, :2] = scale * np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    m[:2, 2] = (ty, tx)
    return m


def _quadrants(h, w, values):
    out = np.empty((h, w), np.uint16)
    out[:h // 2, :w // 2], out[:h // 2, w // 2:] = values[0], values[1]
    out[h // 2:, :w // 2], out[h // 2:, w // 2:] = values[2], values[3]
    return out


# ─── Grid geometry ───────────────────────────────────────────────────────────

def test_grid_counts_round_up_and_edge_tiles_are_partial():
    g = make_grid((1000, 730), ref_px_um=0.5, tile_um=100.0)   # 200 px tiles
    assert g.tile_px == pytest.approx(200.0)
    assert (g.n_rows, g.n_cols) == (5, 4)
    assert g.bounds(0, 0) == (0, 0, 200, 200)
    assert g.bounds(4, 3) == (800, 600, 1000, 730)
    assert g.keep.all() and g.n_kept == 20
    assert g.tile_um == pytest.approx(100.0)


def test_fractional_tiles_cover_the_image_exactly_once():
    g = make_grid((997, 613), ref_px_um=0.37, tile_um=50.0)
    rows = [g.bounds(r, 0)[::2] for r in range(g.n_rows)]
    cols = [g.bounds(0, c)[1::2] for c in range(g.n_cols)]
    for spans, end in ((rows, 997), (cols, 613)):
        assert spans[0][0] == 0 and spans[-1][1] == end
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
        assert all(b > a for a, b in spans)


def test_grid_needs_a_pixel_size():
    with pytest.raises(ValueError):
        make_grid((100, 100), None)


def test_tissue_only_drops_blank_tiles():
    # Brightfield slide: left half pink tissue, right half white glass.
    rgb = np.full((800, 800, 3), 245, np.uint8)
    rgb[:, :400] = (200, 120, 170)
    src = _src(rgb, channel_axis=2, rgb=True, px=1.0)
    tissue = grid_tissue_mask(src, BRIGHTFIELD)
    g = make_grid(src.shape_yx, 1.0, tile_um=200.0, tissue=tissue)
    assert g.keep[:, :2].all() and not g.keep[:, 2:].any()
    assert np.allclose(g.tissue_fraction[:, :2], 1.0, atol=0.02)


# ─── Measurement ─────────────────────────────────────────────────────────────

def test_fluorescence_means_are_exact_per_tile():
    h, w = 400, 600
    c0 = _quadrants(h, w, (10, 20, 30, 40))
    c1 = _quadrants(h, w, (1000, 2000, 3000, 4000))
    src = _src(np.stack([c0, c1]), channel_axis=0, names=["DAPI", "CD3"], px=0.5)
    g = make_grid(src.shape_yx, 0.5, tile_um=50.0)          # 100 px tiles, 4 x 6
    for analysis_um in (0, 1.0, 2.0):
        (m,) = measure_grid(g, [("img", src, np.eye(3), ["DAPI", "CD3"])], analysis_um)
        dapi = m.mean("DAPI").reshape(g.n_rows, g.n_cols)
        cd3 = m.mean("CD3").reshape(g.n_rows, g.n_cols)
        assert np.allclose(dapi[:2, :3], 10) and np.allclose(dapi[2:, 3:], 40)
        assert np.allclose(cd3[:2, 3:], 2000) and np.allclose(cd3[2:, :3], 3000)
        assert np.array_equal(m.counts, m.totals)
    assert analysis_scale(g, 2.0) == pytest.approx(4.0)


def test_brightfield_deconvolution_separates_the_stains():
    h, w = 200, 400
    rgb = np.full((h, w, 3), 240, np.uint8)
    rgb[:, :200] = (70, 60, 150)          # haematoxylin-blue
    rgb[:, 200:] = (240, 110, 180)        # eosin-pink
    src = _src(rgb, channel_axis=2, rgb=True, px=1.0)
    assert stain_options(src)[:3] == [HAEMATOXYLIN, EOSIN, DAB]
    assert default_stains(src, BRIGHTFIELD) == [HAEMATOXYLIN, EOSIN]
    assert default_stains(src, FLUORESCENCE) == ["Red", "Green", "Blue"]
    g = make_grid(src.shape_yx, 1.0, tile_um=200.0)
    (m,) = measure_grid(g, [("he", src, np.eye(3), [HAEMATOXYLIN, EOSIN, RED])], 1.0)
    hem, eos = m.mean(HAEMATOXYLIN), m.mean(EOSIN)
    assert hem[0] > hem[1] and eos[1] > eos[0]
    assert m.mean(RED)[0] == pytest.approx(70) and m.mean(RED)[1] == pytest.approx(240)


def test_moving_image_is_measured_through_its_registration():
    rng = np.random.default_rng(3)
    h, w = 512, 640
    field = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 25)
    ref = ((field - field.min()) / np.ptp(field) * 3000 + 100).astype(np.uint16)
    # combined maps raw moving pixels to reference pixels: moving(m) = ref(T m).
    T = _similarity_yx(1.1, 8.0, -40.0, -30.0)
    moving = cv2.warpAffine(ref, to_xy(T)[:2], (720, 620),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    ref_src = _src(ref, px=0.5, name="ref.tif")
    mov_src = _src(moving, px=0.5, name="mov.tif")
    g = make_grid(ref_src.shape_yx, 0.5, tile_um=64.0)
    a, b = measure_grid(g, [("ref", ref_src, np.eye(3), ["C0"]),
                            ("mov", mov_src, T, ["C0"])], 1.0)
    full = b.counts == b.totals
    assert full.sum() >= 0.5 * full.size
    assert np.allclose(b.mean("C0")[full], a.mean("C0")[full], rtol=0.01)


def test_tiles_outside_the_moving_image_are_empty(tmp_path):
    ref = np.full((200, 400), 100, np.uint16)
    half = np.full((200, 200), 50, np.uint16)
    g = make_grid((200, 400), 1.0, tile_um=100.0)
    images = [("ref", _src(ref, px=1.0), np.eye(3), ["C0"]),
              ("half", _src(half, px=1.0), np.eye(3), ["C0"])]
    a, b = measure_grid(g, images, 1.0)
    assert np.allclose(b.mean("C0")[[0, 1, 4, 5]], 50)
    assert np.isnan(b.mean("C0")[[2, 3, 6, 7]]).all()
    assert (b.counts[[2, 3, 6, 7]] == 0).all()

    path = tmp_path / "grid.csv"
    n = write_csv(path, g, [a, b])
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert n == len(rows) == 8 * 2
    assert tuple(rows[0].keys()) == CSV_COLUMNS
    half_rows = {r["tile_id"]: r for r in rows if r["image"] == "half"}
    assert half_rows["r0_c3"]["mean_intensity"] == "" and half_rows["r0_c3"]["coverage"] == "0.0"
    assert float(half_rows["r1_c1"]["mean_intensity"]) == 50
    first = rows[0]
    assert (first["tile_id"], first["unit"], first["y1_um"]) == ("r0_c0", "raw", "100.0")


def test_only_kept_tiles_are_measured_and_written(tmp_path):
    img = np.full((200, 200), 7, np.uint16)
    mask = np.zeros((20, 20), np.uint8)
    mask[:10, :10] = 255
    g = make_grid((200, 200), 1.0, tile_um=100.0, tissue=(mask, (10.0, 10.0)))
    assert g.kept_tiles() == [(0, 0)]
    (m,) = measure_grid(g, [("img", _src(img, px=1.0), np.eye(3), ["C0"])], 1.0)
    assert m.counts[0] > 0 and (m.counts[1:] == 0).all()
    assert write_csv(tmp_path / "g.csv", g, [m]) == 1
