"""Landmark / affine / session files and the registered-image export."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import tifffile

from imgreg.export import (
    affine_record, combined_affine, export_levels, export_registered, load_affine,
    load_landmarks, load_session, save_affine, save_landmarks, save_session,
)
from imgreg.io import open_image
from imgreg.registration import apply_affine, flip_matrix, to_xy


def _similarity_yx(scale, deg, ty, tx):
    t = np.radians(deg)
    m = np.eye(3)
    m[:2, :2] = scale * np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    m[:2, 2] = (ty, tx)
    return m


def test_landmarks_round_trip(tmp_path):
    ref = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]])
    mov = ref * 2
    fit = _similarity_yx(1.1, 5.0, 3.0, 4.0)
    path = tmp_path / "lm.json"
    save_landmarks(path, ref, mov, fit_affine_yx=fit, flip_h=True, model="affine",
                   reference_file="a.tif", moving_file="b.svs")

    out = load_landmarks(path)

    assert np.array_equal(out["reference_landmarks_yx"], ref)
    assert np.array_equal(out["moving_landmarks_yx"], mov)
    assert np.allclose(out["affine_3x3_yx"], fit)
    assert out["flip_h"] and not out["flip_v"]
    assert out["model"] == "affine" and out["moving_file"] == "b.svs"


def test_palms_landmark_files_load(tmp_path):
    path = tmp_path / "palms.json"
    path.write_text(json.dumps({"xenium_landmarks_yx": [[1, 2], [3, 4]],
                                "he_landmarks_yx": [[5, 6], [7, 8]],
                                "flip_v": True, "he_filename": "he.ome.tif"}))
    out = load_landmarks(path)
    assert out["reference_landmarks_yx"].shape == (2, 2)
    assert np.array_equal(out["moving_landmarks_yx"], [[5, 6], [7, 8]])
    assert out["flip_v"] and out["moving_file"] == "he.ome.tif"


def test_affine_files_carry_the_flip_and_both_conventions(tmp_path):
    shape = (400, 300)
    fit = _similarity_yx(1.25, 20.0, 50.0, -10.0)
    rec = affine_record(fit, shape, flip_h=True, reference_px_um=0.5, moving_px_um=0.625)
    csv = save_affine(tmp_path / "reg_affine.json", rec)

    combined = combined_affine(fit, shape, False, True)
    assert np.allclose(load_affine(tmp_path / "reg_affine.json"), combined)
    assert np.allclose(load_affine(csv), combined)
    assert np.allclose(np.loadtxt(csv, delimiter=","), to_xy(combined))

    # The micrometre version maps a moving point in um to a reference point in um.
    p_mov = np.array([[120.0, 80.0]])
    p_ref = apply_affine(combined, p_mov)
    um = np.asarray(rec["combined_affine_um_yx"])
    assert np.allclose(apply_affine(um, p_mov * 0.625), p_ref * 0.5)


def test_session_round_trip_with_relative_paths(tmp_path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name in ("ref.tif", "mov.tif"):
        (img_dir / name).write_bytes(b"x")
    images = [
        {"path": str(img_dir / "ref.tif"), "scene": 0},
        {"path": str(img_dir / "mov.tif"), "scene": 0, "flip_h": True,
         "fine": np.eye(3) * 2, "coarse": None, "fine_source": "nuclei",
         "reference_landmarks_yx": np.array([[1.0, 2.0]]),
         "moving_landmarks_yx": np.array([[3.0, 4.0]])},
    ]
    save_session(tmp_path / "s.json", 0, images)

    # Move the whole folder; the relative paths still resolve.
    moved = tmp_path.parent / (tmp_path.name + "_moved")
    tmp_path.rename(moved)
    out = load_session(moved / "s.json")

    assert out["reference"] == 0
    assert out["images"][1]["path"] == str((moved / "imgs" / "mov.tif").resolve())
    assert np.allclose(out["images"][1]["fine"], np.eye(3) * 2)
    assert out["images"][1]["coarse"] is None
    assert out["images"][1]["moving_landmarks_yx"].shape == (1, 2)
    assert out["images"][0]["moving_landmarks_yx"].shape == (0, 2)


# ── registered-image export ──────────────────────────────────────────────────

def _texture(shape, seed=0):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (shape[0] // 8 + 1, shape[1] // 8 + 1), dtype=np.uint8)
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)


@pytest.mark.parametrize("kind", ["rgb", "channels", "gray"])
def test_export_matches_a_whole_image_warp(tmp_path, kind):
    h, w = 700, 600
    planes = [_texture((h, w), seed=i) for i in range(3)]
    if kind == "rgb":
        data = np.stack(planes, axis=-1)
        tifffile.imwrite(tmp_path / "mov.tif", data, photometric="rgb")
    elif kind == "channels":
        data = np.stack(planes).astype(np.uint16) * 100
        tifffile.imwrite(tmp_path / "mov.ome.tif", data, ome=True, metadata={"axes": "CYX"})
    else:
        data = planes[0]
        tifffile.imwrite(tmp_path / "mov.tif", data)
    src = open_image(next(tmp_path.glob("mov*")))
    fit = _similarity_yx(1.1, 17.0, 90.0, -40.0)
    combined = combined_affine(fit, src.shape_yx, False, True)
    ref_shape = (1100, 1000)

    out = tmp_path / "registered.ome.tif"
    export_registered(out, src, combined, ref_shape, reference_px_um=0.5)

    # The same resampling done in one call over the whole image.
    m = to_xy(np.linalg.inv(combined))[:2]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    if kind == "channels":
        want = np.stack([cv2.warpAffine(p, m, (ref_shape[1], ref_shape[0]), flags=flags)
                         for p in data])
    else:
        want = cv2.warpAffine(data, m, (ref_shape[1], ref_shape[0]), flags=flags)

    with tifffile.TiffFile(out) as tif:
        series = tif.series[0]
        got = series.asarray()
        assert len(series.levels) == len(export_levels(ref_shape)) > 1
        assert tif.pages.first.tilewidth == 512
    assert got.shape == want.shape
    # OpenCV quantises bilinear sample positions to 1/32 px relative to each
    # call's origin, so a tile and the whole image can differ by a gradient's
    # worth of 1/32 px at a few pixels: tiny, and proportional to the data range.
    diff = np.abs(got.astype(np.int64) - want.astype(np.int64))
    assert diff.mean() < 0.002 * float(data.max())
    assert diff.max() <= 0.02 * float(data.max())

    back = open_image(out)
    assert back.pixel_size_um == pytest.approx(0.5)
    assert back.shape_yx == ref_shape
    src.close()
    back.close()


def test_export_levels_halve_until_small():
    levels = export_levels((5000, 3000))
    assert levels[0] == (1, 5000, 3000)
    assert [s for s, _, _ in levels] == [1, 2, 4, 8]
    assert levels[-1] == (8, 625, 375)
