"""Coarse alignment, flips and landmark fits, on images built here.

Ported from PALMS (tests/test_coarse_align.py, tests/test_registration.py) and
extended to the reference/moving generalisation: either image may be brightfield
or fluorescence, and the frame rule (fits map the *flipped* moving frame) must
hold end to end.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from imgreg.registration import (
    BRIGHTFIELD, FLUORESCENCE, RegImage, apply_affine, as_rgb_yxc, coarse_align,
    compute_coarse_affine, compute_landmark_affine, decompose, disagreement_px,
    flip_matrix, pick_level, to_xy,
)

FAST = dict(rotation_step=5.0, n_scales=3, scale_band=0.25)


def _blobs(shape=(240, 200), n=45, seed=0, radius=(6, 18), support=None):
    """A synthetic tissue-like field: structure at the architecture scale."""
    rng = np.random.default_rng(seed)
    fld = np.zeros(shape, dtype=np.float32)
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
    for _ in range(n):
        cy, cx = rng.uniform(0, shape[0]), rng.uniform(0, shape[1])
        r = rng.uniform(*radius)
        fld += np.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * r * r)).astype(np.float32)
    fld /= fld.max()
    if support is not None:
        fld *= support
    return fld


def _similarity_xy(scale, deg, tx=0.0, ty=0.0):
    t = np.radians(deg)
    return np.array([[scale * np.cos(t), -scale * np.sin(t), tx],
                     [scale * np.sin(t), scale * np.cos(t), ty],
                     [0.0, 0.0, 1.0]])


def _target_from(source, scale, deg, out_shape, mirror=False):
    """Render *source* into a target frame through a known transform (x, y)."""
    sh, sw = source.shape
    M = _similarity_xy(scale, deg)
    if mirror:
        M = M @ np.array([[-1.0, 0.0, sw - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    c = M @ np.array([sw / 2.0, sh / 2.0, 1.0])
    M[0, 2] += out_shape[1] / 2.0 - c[0]
    M[1, 2] += out_shape[0] / 2.0 - c[1]
    return cv2.warpAffine(source, M[:2, :], (out_shape[1], out_shape[0])), M


def _angle_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def _brightfield(density):
    """An H&E-like RGB rendering of a 0-1 density: haematoxylin darkens green most."""
    rgb = np.empty(density.shape + (3,), dtype=np.uint8)
    rgb[..., 0] = 240 - 120 * density
    rgb[..., 1] = 250 - 220 * density
    rgb[..., 2] = 240 - 80 * density
    return rgb


# ── the search ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("scale,deg", [(1.0, 37.0), (1.3, -112.0), (0.75, 4.0)])
def test_a_known_similarity_comes_back(scale, deg):
    source = _blobs(seed=1)
    target, truth = _target_from(source, scale, deg, (260, 300))

    result = compute_coarse_affine(target, source, scale_prior=scale, mirror=False, **FAST)

    want = decompose(to_xy(truth))
    assert result.scale == pytest.approx(want["scale"], rel=0.02)
    assert abs(_angle_diff(result.rotation_deg, want["rotation_deg"])) < 1.0
    assert not result.mirrored
    assert result.confident


def test_a_wrong_scale_prior_is_recovered_from():
    source = _blobs(seed=2)
    target, truth = _target_from(source, 1.20, 22.0, (280, 280))

    result = compute_coarse_affine(target, source, scale_prior=1.20 * 1.12, mirror=False, **FAST)

    assert result.scale == pytest.approx(decompose(to_xy(truth))["scale"], rel=0.02)
    assert abs(_angle_diff(result.rotation_deg, 22.0)) < 1.0


def test_a_mirrored_source_is_detected_and_factored_out():
    source = _blobs(seed=5)
    sh, sw = source.shape
    target, _ = _target_from(source, 1.1, 15.0, (300, 300), mirror=True)

    result = compute_coarse_affine(target, source, scale_prior=1.1,
                                   source_shape_yx=(sh, sw), mirror=True, **FAST)

    assert result.mirrored
    assert np.linalg.det(result.affine_3x3_yx[:2, :2]) > 0, "the reflection must be factored out"
    combined = result.affine_3x3_yx @ flip_matrix((sh, sw), False, True)
    assert np.linalg.det(combined[:2, :2]) < 0


def test_unrelated_images_are_reported_as_not_confident():
    result = compute_coarse_affine(_blobs(seed=6), _blobs(seed=7, n=90, radius=(2, 5)),
                                   scale_prior=1.0, mirror=False, **FAST)
    assert not result.confident
    assert "LOW CONFIDENCE" in result.summary()


# ── the reference/moving orchestration ───────────────────────────────────────

def _cross_modality_pair(mirror_moving=False):
    """Fluorescence reference (C, Y, X) and brightfield moving (Y, X, 3) of one tissue."""
    density = _blobs(shape=(400, 360), n=120, seed=11)
    ref_plane, truth_xy = _target_from(density, 1.25, 30.0, (520, 520))
    dapi = (ref_plane * 4000 + 100).astype(np.uint16)
    other = np.full_like(dapi, 50)
    ref = RegImage([np.stack([other, dapi])], FLUORESCENCE, channel_axis=0, channel=1,
                   pixel_size_um=0.4)
    moving = density[:, ::-1] if mirror_moving else density
    mov = RegImage([_brightfield(np.ascontiguousarray(moving))], BRIGHTFIELD,
                   channel_axis=2, pixel_size_um=0.5)
    return ref, mov, to_xy(truth_xy)


def test_coarse_align_works_across_modalities():
    ref, mov, truth_yx = _cross_modality_pair()

    result = coarse_align(ref, mov)

    assert result.scale_source == "metadata"
    assert result.confident
    assert not result.mirrored
    assert disagreement_px(result.affine_3x3_yx, truth_yx, mov.shape_yx) < 3.0


def test_a_flipped_moving_image_is_aligned_in_the_flipped_frame():
    """The frame rule: the fit maps the flipped moving frame, composed as fit @ flip."""
    ref, mov, truth_yx = _cross_modality_pair(mirror_moving=True)

    ticked = coarse_align(ref, mov, flip_h=True)
    assert not ticked.mirrored
    assert disagreement_px(ticked.affine_3x3_yx, truth_yx, mov.shape_yx) < 3.0

    # Unticked, the search finds the mirror itself and asks for the flip rather
    # than baking a reflection into the matrix: the same fit comes back.
    unticked = coarse_align(ref, mov)
    assert unticked.mirrored
    assert disagreement_px(unticked.affine_3x3_yx, ticked.affine_3x3_yx, mov.shape_yx) < 3.0


# ── landmarks ────────────────────────────────────────────────────────────────

def _similarity_yx(scale, deg, ty, tx):
    return to_xy(_similarity_xy(scale, deg, tx, ty))


def test_landmark_similarity_recovers_a_known_transform():
    truth = _similarity_yx(1.37, 23.0, 40.0, -15.0)
    mov = np.array([[10, 20], [300, 40], [150, 400], [500, 500.0]])
    ref = apply_affine(truth, mov)

    affine, residuals = compute_landmark_affine(ref, mov)

    assert np.allclose(affine, truth, atol=1e-8)
    assert residuals.max() < 1e-8
    d = decompose(affine)
    assert d["scale"] == pytest.approx(1.37)
    assert d["rotation_deg"] == pytest.approx(decompose(truth)["rotation_deg"])


def test_landmark_affine_absorbs_shear_that_a_similarity_cannot():
    truth = np.array([[1.2, 0.3, 5.0], [-0.1, 0.9, 7.0], [0, 0, 1.0]])
    mov = np.array([[0, 0], [100, 0], [0, 100], [100, 120.0], [50, 70]])
    ref = apply_affine(truth, mov)

    affine, residuals = compute_landmark_affine(ref, mov, model="affine")
    assert np.allclose(affine, truth, atol=1e-8)

    _, sim_residuals = compute_landmark_affine(ref, mov, model="similarity")
    assert sim_residuals.max() > 1.0


def test_landmark_fits_refuse_what_they_cannot_do():
    pts = np.array([[0, 0], [1, 1.0]])
    with pytest.raises(ValueError, match="at least 3"):
        compute_landmark_affine(pts, pts, model="affine")
    with pytest.raises(ValueError, match="counts differ"):
        compute_landmark_affine(pts, pts[:1])
    with pytest.raises(ValueError, match="unknown model"):
        compute_landmark_affine(pts, pts, model="projective")


def test_landmarks_must_be_fitted_in_the_flipped_frame():
    """Clicked points are layer (unflipped) coordinates; the fit takes them flipped."""
    shape = (400, 300)
    truth = _similarity_yx(0.8, -40.0, 100.0, 60.0)          # flipped frame -> reference
    flip = flip_matrix(shape, True, True)
    clicked = np.array([[20, 30], [350, 40], [200, 280], [60, 250.0]])
    ref = apply_affine(truth @ flip, clicked)

    fit, _ = compute_landmark_affine(ref, apply_affine(flip, clicked))

    assert np.allclose(fit, truth, atol=1e-8)
    assert np.allclose(apply_affine(fit @ flip, clicked), ref, atol=1e-6)


# ── small helpers ────────────────────────────────────────────────────────────

def test_flip_matrix_is_an_involution():
    shape = (400, 250)
    for fv, fh in [(True, False), (False, True), (True, True)]:
        m = flip_matrix(shape, fv, fh)
        assert np.allclose(m @ m, np.eye(3))
    assert np.allclose(flip_matrix(shape, False, False), np.eye(3))
    assert np.allclose(apply_affine(flip_matrix(shape, False, True), [[0, 0]]), [[0, 249]])


def test_decompose_reads_the_rotation_sign_correctly():
    m = _similarity_yx(2.0, 30.0, 0, 0)
    assert decompose(m)["rotation_deg"] == pytest.approx(
        np.degrees(np.arctan2(m[0, 1], m[0, 0])))
    assert decompose(m)["scale"] == pytest.approx(2.0)
    assert not decompose(m)["mirrored"]
    assert decompose(m @ flip_matrix((10, 10), False, True))["mirrored"]


def test_pick_level_chooses_by_size_not_by_position():
    pyramid = [np.zeros((2000, 1600)), np.zeros((1000, 800)), np.zeros((500, 400)),
               np.zeros((250, 200))]
    assert pick_level(pyramid, 384) == 2
    cyx = [np.zeros((3, 2000, 1600)), np.zeros((3, 500, 400)), np.zeros((3, 100, 80))]
    assert pick_level(cyx, 384, channel_axis=0) == 1


def test_as_rgb_yxc_normalises_layouts():
    rgb = np.random.default_rng(0).integers(0, 255, (20, 30, 3), dtype=np.uint8)
    assert np.array_equal(as_rgb_yxc(np.transpose(rgb, (2, 0, 1))), rgb)
    assert np.array_equal(as_rgb_yxc(np.transpose(rgb, (2, 0, 1)), channel_axis=0), rgb)
    assert as_rgb_yxc(rgb) is rgb
