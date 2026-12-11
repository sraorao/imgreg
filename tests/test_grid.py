"""The tile grid, per-tile stain means and the long-format CSV."""

from __future__ import annotations

import csv

import cv2
import numpy as np
import pytest
import tifffile

import imgreg.grid as grid_mod
from imgreg.grid import (
    CSV_COLUMNS, DAB, EOSIN, HAEMATOXYLIN, RED, analysis_scale, default_stains, grid_tissue_mask,
    heatmap_rgba, make_grid, measure_grid, plan_blocks, stain_options, tile_values, value_limits,
    write_csv,
)
from imgreg.io import ImageSource, open_image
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


# ─── Parallelism ─────────────────────────────────────────────────────────────

def _files(tmp_path):
    """An RGB TIFF reference and a CYX OME-TIFF, both real files, with a pyramid."""
    rng = np.random.default_rng(9)
    rgb = cv2.GaussianBlur(rng.integers(40, 250, (600, 700, 3), dtype=np.uint8), (0, 0), 3)
    ref = tmp_path / "ref.tif"
    tifffile.imwrite(ref, rgb, photometric="rgb", tile=(128, 128))
    cyx = np.stack([cv2.GaussianBlur(rng.integers(0, 4000, (560, 640)).astype(np.uint16),
                                     (0, 0), 4) for _ in range(2)])
    mov = tmp_path / "mov.ome.tif"
    tifffile.imwrite(mov, cyx, ome=True, tile=(128, 128),
                     metadata={"axes": "CYX", "Channel": {"Name": ["DAPI", "CD8"]}})
    return open_image(ref), open_image(mov)


def test_processes_and_threads_give_the_same_answer(tmp_path):
    ref, mov = _files(tmp_path)
    g = make_grid(ref.shape_yx, 0.5, tile_um=40.0)
    T = np.array([[0.98, 0.06, 15.0], [-0.06, 0.98, 30.0], [0, 0, 1]])
    images = [("ref", ref, np.eye(3), [HAEMATOXYLIN, EOSIN, RED]),
              ("mov", mov, T, ["CD8", "DAPI"])]
    for um in (0.5, 1.5):
        a = measure_grid(g, images, um, workers=2, processes=False)
        b = measure_grid(g, images, um, workers=2, processes=True)
        for x, y in zip(a, b):
            assert np.array_equal(x.counts, y.counts) and np.array_equal(x.totals, y.totals)
            for st in x.sums:
                assert np.allclose(x.mean(st), y.mean(st), rtol=1e-9, equal_nan=True)
        assert (a[0].counts > 0).all() and (a[1].counts == 0).any()


def test_auto_mode_uses_threads_for_images_not_on_disk(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a process pool was started")

    monkeypatch.setattr(grid_mod, "ProcessPoolExecutor", refuse)
    img = np.full((512, 512), 9, np.uint16)
    g = make_grid(img.shape, 0.25, tile_um=16.0)
    (m,) = measure_grid(g, [("img", _src(img, px=0.25), np.eye(3), ["C0"])], 0, workers=8)
    assert np.allclose(m.mean("C0"), 9)
    with pytest.raises(ValueError):
        measure_grid(g, [("img", _src(img, px=0.25), np.eye(3), ["C0"])], 0, processes=True)


def test_blocks_shrink_until_every_worker_has_work():
    g = make_grid((2048, 2048), 1.0, tile_um=100.0)
    assert len(plan_blocks(g, 1.0, 2048, 2048, workers=1)) == 4           # 1024 px blocks
    assert len(plan_blocks(g, 1.0, 2048, 2048, workers=8)) >= 32
    assert len(plan_blocks(g, 1.0, 2048, 2048, workers=64)) == 64          # floor: 256 px
    g.keep[:] = False
    g.keep[0, 0] = True
    assert len(plan_blocks(g, 1.0, 2048, 2048, workers=8)) == 1


def test_a_broken_process_pool_falls_back_to_threads(tmp_path, monkeypatch):
    from concurrent.futures.process import BrokenProcessPool

    class Broken:
        def __init__(self, *a, **k):
            pass

        def submit(self, *a, **k):
            raise BrokenProcessPool("worker died")

        def shutdown(self, *a, **k):
            pass

    ref, _ = _files(tmp_path)
    g = make_grid(ref.shape_yx, 0.5, tile_um=40.0)
    images = [("ref", ref, np.eye(3), [RED])]
    want = measure_grid(g, images, 1.0, processes=False)
    monkeypatch.setattr(grid_mod, "ProcessPoolExecutor", Broken)
    with pytest.warns(RuntimeWarning, match="threads instead"):
        got = measure_grid(g, images, 1.0, workers=4, processes=True)
    assert np.allclose(got[0].mean(RED), want[0].mean(RED))


def test_auto_mode_keeps_small_jobs_on_threads(tmp_path, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a process pool was started")

    monkeypatch.setattr(grid_mod, "ProcessPoolExecutor", refuse)
    ref, _ = _files(tmp_path)                       # a real file, but tiny
    g = make_grid(ref.shape_yx, 0.5, tile_um=40.0)
    measure_grid(g, [("ref", ref, np.eye(3), [RED])], 0, workers=40)



def test_heatmap_colours_kept_tiles_and_leaves_the_rest_clear():
    img = np.zeros((300, 300), np.uint16)
    img[:, 100:200], img[:, 200:] = 50, 100
    g = make_grid(img.shape, 1.0, tile_um=100.0)
    g.keep[2, :] = False
    (m,) = measure_grid(g, [("img", _src(img, px=1.0), np.eye(3), ["C0"])], 1.0)
    values = tile_values(g, m, "C0")
    assert np.allclose(values[:2], [[0, 50, 100]] * 2) and np.isnan(values[2]).all()
    assert value_limits(values, 0, 100) == (0.0, 100.0)
    assert value_limits(np.full((2, 2), np.nan)) == (0.0, 1.0)
    grey = lambda v: np.column_stack([v, v, v, np.ones_like(v)])  # noqa: E731
    rgba = heatmap_rgba(values, grey, (0.0, 100.0), alpha=0.5)
    assert rgba.shape == (3, 3, 4)
    assert np.allclose(rgba[0, :, 0], [0, 0.5, 1]) and np.allclose(rgba[:2, :, 3], 0.5)
    assert np.all(rgba[2] == 0)
