"""Fine registration from nuclei in both images, on point sets and images built here.

The fit tests are ported from PALMS (tests/test_nuclei_align.py); the
fluorescence detector and the two-sided orchestration are new.
"""

from __future__ import annotations

import numpy as np
import pytest

from imgreg.nuclei import (
    MIN_ENRICHMENT, _weighted_similarity, bracket_seed, detect_brightfield_nuclei,
    detect_fluorescence_nuclei, fine_align, fit_nuclei_similarity, haematoxylin_od, hed_od,
)
from imgreg.registration import (
    BRIGHTFIELD, FLUORESCENCE, RegImage, apply_affine, disagreement_px, flip_matrix,
)

PIXEL_SIZE = 0.2125
SPACING_UM = 6.0


def _similarity_yx(scale, deg, ty, tx):
    t = np.radians(deg)
    m = np.eye(3)
    m[:2, :2] = scale * np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    m[:2, 2] = (ty, tx)
    return m


def _nuclei(n=4000, seed=0, spacing_um=SPACING_UM):
    """Uniform-random points (not a lattice: a lattice is ambiguous by one spacing)."""
    rng = np.random.default_rng(seed)
    spacing_px = spacing_um / PIXEL_SIZE
    lam = np.log(2.0) / (np.pi * spacing_px ** 2)
    side = np.sqrt(n / lam)
    return rng.uniform(0, side, (n, 2))


def _nudge(matrix, shift_um, deg=0.0):
    return _similarity_yx(1.0, deg, shift_um / PIXEL_SIZE, shift_um / PIXEL_SIZE) @ matrix


# ── the fit ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("scale,deg", [(1.0, 0.0), (1.2891, -89.88), (2.3532, 180.0)])
def test_a_known_similarity_comes_back(scale, deg):
    truth = _similarity_yx(scale, deg, 300.0, -120.0)
    target = _nuclei(3000, seed=1)
    source = apply_affine(np.linalg.inv(truth), target)

    # bracket=False here and below where the bracket is not what is being tested:
    # it scores 525 hypotheses on up to 2,000 points and dominates the runtime.
    result = fit_nuclei_similarity(target, source, _nudge(truth, 8.0), pixel_size_um=PIXEL_SIZE,
                                   bracket=False)

    assert result.confident
    residual = np.linalg.norm(apply_affine(result.affine_3x3_yx, source) - target, axis=1)
    assert np.median(residual) * PIXEL_SIZE < 0.05


def test_it_recovers_from_a_seed_several_nucleus_spacings_out():
    truth = _similarity_yx(1.2891, -89.88, 300.0, -120.0)
    target = _nuclei(4000, seed=2)
    source = apply_affine(np.linalg.inv(truth), target)

    result = fit_nuclei_similarity(target, source, _nudge(truth, 15.0), pixel_size_um=PIXEL_SIZE,
                                   bracket=False)

    residual = np.linalg.norm(apply_affine(result.affine_3x3_yx, source) - target, axis=1)
    assert np.median(residual) * PIXEL_SIZE < 0.1
    assert result.seed_shift_um > 5.0


def test_unrelated_point_sets_are_reported_as_not_confident():
    """With the bracket on, as in production: it gets every chance to find structure."""
    result = fit_nuclei_similarity(_nuclei(800, seed=3), _nuclei(800, seed=99), np.eye(3),
                                   pixel_size_um=PIXEL_SIZE)
    assert not result.confident
    assert result.enrichment < MIN_ENRICHMENT


def test_a_source_with_no_targets_at_all_stays_at_the_seed():
    """It must not collapse the cloud onto the origin (which scores as confident)."""
    result = fit_nuclei_similarity(_nuclei(800, seed=13), _nuclei(800, seed=14) + 1e5,
                                   np.eye(3), pixel_size_um=PIXEL_SIZE)
    assert np.allclose(result.affine_3x3_yx, np.eye(3), atol=1e-6)
    assert not result.confident


def test_too_few_nuclei_is_refused_rather_than_fitted():
    target = _nuclei(3000, seed=5)
    with pytest.raises(ValueError, match="not enough nuclei"):
        fit_nuclei_similarity(target, target[:10], np.eye(3), pixel_size_um=PIXEL_SIZE)


def test_the_fit_never_introduces_a_reflection():
    target = _nuclei(2000, seed=6)
    mirrored = target * np.array([1.0, -1.0])
    assert np.linalg.det(_weighted_similarity(mirrored, target, np.ones(len(target)))[:2, :2]) > 0
    result = fit_nuclei_similarity(target, mirrored, np.eye(3), pixel_size_um=PIXEL_SIZE,
                                   bracket=False)
    assert np.linalg.det(result.affine_3x3_yx[:2, :2]) > 0
    assert not result.confident


def test_weighted_similarity_honours_its_weights():
    truth = _similarity_yx(1.7, 33.0, 12.0, -4.0)
    src = _nuclei(500, seed=7)
    dst = apply_affine(truth, src)
    dst[:50] += 5000.0
    weights = np.ones(len(src))
    weights[:50] = 1e-9
    assert np.allclose(_weighted_similarity(src, dst, weights), truth, atol=1e-6)


def _realistic_scene(n=30000, seed=1, spacing_um=6.0, recall=0.4, spurious=0.6, jitter_um=0.9):
    """Two detection sets with the partial correspondence real data has."""
    rng = np.random.default_rng(seed)
    spacing_px = spacing_um / PIXEL_SIZE
    lam = np.log(2.0) / (np.pi * spacing_px ** 2)
    side = np.sqrt(n / lam)
    target = rng.uniform(0, side, (n, 2))
    matched = rng.random(n) < recall
    detections = target[matched] + rng.normal(0, jitter_um / PIXEL_SIZE, (int(matched.sum()), 2))
    noise = rng.uniform(0, side, (int(spurious * matched.sum()), 2))
    return target, np.vstack([detections, noise])


def test_a_scale_error_defeats_the_anneal_and_the_bracket_fixes_it():
    from scipy.spatial import cKDTree

    target, source = _realistic_scene()
    centre = (source.max(0) + source.min(0)) / 2
    t = np.radians(0.5)
    a = np.eye(3)
    a[:2, :2] = 1.03 * np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    a[:2, 2] = centre - a[:2, :2] @ centre
    seed = np.linalg.inv(a)
    shape = tuple(source.max(0))

    alone = fit_nuclei_similarity(target, source, seed, pixel_size_um=PIXEL_SIZE,
                                  image_shape_yx=shape, bracket=False)
    assert not alone.confident

    tree = cKDTree(target)
    spacing = float(np.median(tree.query(target[::10], k=2)[0][:, 1]))
    bracketed, _ = bracket_seed(tree, source, seed, PIXEL_SIZE, shape, spacing, sample=500)
    fixed = fit_nuclei_similarity(target, source, bracketed, pixel_size_um=PIXEL_SIZE,
                                  image_shape_yx=shape, bracket=False)
    assert fixed.confident
    residual = np.linalg.norm(apply_affine(fixed.affine_3x3_yx, source) - source, axis=1)
    assert np.median(residual) * PIXEL_SIZE < 0.5


# ── detectors ────────────────────────────────────────────────────────────────

def _density(shape, centres, radius):
    density = np.zeros(shape, dtype=np.float32)
    reach = int(np.ceil(4 * radius))
    for cy, cx in centres:
        y0, y1 = max(0, int(cy) - reach), min(shape[0], int(cy) + reach + 1)
        x0, x1 = max(0, int(cx) - reach), min(shape[1], int(cx) + reach + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        density[y0:y1, x0:x1] += np.exp(
            -((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * radius ** 2)).astype(np.float32)
    return np.clip(density, 0, 1)


def _he(shape, centres, radius=4.0):
    d = _density(shape, centres, radius)
    rgb = np.empty(shape + (3,), dtype=np.uint8)
    rgb[..., 0] = 235 - 120 * d
    rgb[..., 1] = 170 - 140 * d
    rgb[..., 2] = 225 - 80 * d
    return rgb


def _dapi(shape, centres, radius=6.0):
    return (_density(shape, centres, radius) * 3000 + 200).astype(np.uint16)


def _sorted(points):
    return points[np.lexsort((points[:, 1], points[:, 0]))][:, :2]


CENTRES = np.array([(40.0, 60.0), (120.0, 200.0), (220.0, 330.0), (70.0, 300.0)])


def test_brightfield_detector_finds_the_nuclei_that_are_there():
    found = detect_brightfield_nuclei(_he((300, 400), CENTRES), pixel_size_um=0.2735)
    assert len(found) == len(CENTRES)
    assert np.allclose(_sorted(found), _sorted(CENTRES), atol=0.6)


def test_hed_od_matches_skimage_rgb2hed():
    from skimage.color import rgb2hed

    rng = np.random.default_rng(5)
    rgb8 = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
    want = rgb2hed(rgb8.astype(np.float64) / 255.0)
    assert np.allclose(hed_od(rgb8), want, atol=1e-5)
    assert np.allclose(hed_od(rgb8.astype(np.uint16) * 257), want, atol=1e-5)
    as_float = rgb8.astype(np.float32) / 255
    assert np.allclose(hed_od(as_float), want, atol=1e-5)
    assert np.array_equal(as_float, rgb8.astype(np.float32) / 255)      # input untouched
    assert hed_od(np.dstack([rgb8, rgb8[..., :1]])).shape == (64, 80, 3)   # RGBA


def test_brightfield_detector_accepts_channel_first():
    rgb = _he((300, 400), CENTRES)
    a = detect_brightfield_nuclei(rgb, 0.2735)
    b = detect_brightfield_nuclei(np.transpose(rgb, (2, 0, 1)), 0.2735, channel_axis=0)
    assert np.allclose(_sorted(a), _sorted(b))
    assert np.allclose(haematoxylin_od(rgb), haematoxylin_od(rgb.astype(np.uint16) * 257),
                       atol=1e-3)


def test_fluorescence_detector_finds_the_nuclei_that_are_there():
    found = detect_fluorescence_nuclei(_dapi((300, 400), CENTRES), pixel_size_um=0.5)
    assert len(found) == len(CENTRES)
    assert np.allclose(_sorted(found), _sorted(CENTRES), atol=0.6)


def test_fluorescence_detector_reads_the_requested_channel():
    stack = np.stack([np.full((300, 400), 100, np.uint16), _dapi((300, 400), CENTRES)])
    found = detect_fluorescence_nuclei(stack, 0.5, channel_axis=0, channel=1)
    assert len(found) == len(CENTRES)


@pytest.mark.parametrize("kind", ["brightfield", "fluorescence"])
def test_a_nucleus_on_a_tile_boundary_is_found_once(kind):
    centres = np.array([(64.0, 64.0), (64.0, 128.0), (128.0, 64.0), (30.0, 30.0)])
    if kind == "brightfield":
        img, detect, px = _he((200, 200), centres), detect_brightfield_nuclei, 0.2735
    else:
        img, detect, px = _dapi((200, 200), centres, radius=4.0), detect_fluorescence_nuclei, 0.3
    whole = detect(img, px, tile=4096)
    tiled = detect(img, px, tile=64)
    assert len(tiled) == len(whole) == len(centres)
    assert np.allclose(_sorted(whole), _sorted(tiled), atol=1e-6)


@pytest.mark.parametrize("kind", ["brightfield", "fluorescence"])
def test_the_detectors_are_physical_not_pixel_based(kind):
    centres = np.array([(60.0, 80.0), (160.0, 240.0), (260.0, 360.0)])
    if kind == "brightfield":
        fine, detect = _he((320, 420), centres, radius=6.0), detect_brightfield_nuclei
    else:
        fine, detect = _dapi((320, 420), centres, radius=8.0), detect_fluorescence_nuclei
    coarse = np.ascontiguousarray(fine[::2, ::2])
    a = _sorted(detect(fine, 0.25))
    b = _sorted(detect(coarse, 0.50)) * 2.0
    assert len(a) == len(b) == len(centres)
    assert np.abs(a - b).max() < 2.0


def test_background_only_images_give_no_nuclei():
    assert len(detect_brightfield_nuclei(np.full((256, 256, 3), 250, np.uint8), 0.2735)) == 0
    assert len(detect_fluorescence_nuclei(np.full((256, 256), 300, np.uint16), 0.5,
                                          limits=(200.0, 3200.0, 0.2))) == 0


# ── end to end: nuclei in both images ────────────────────────────────────────

def _scattered(n, shape, min_sep, seed):
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    pts = []
    for p in rng.uniform([10, 10], [shape[0] - 10, shape[1] - 10], (30 * n, 2)):
        if len(pts) >= n:
            break
        if pts and cKDTree(pts).query(p)[0] < min_sep:
            continue
        pts.append(p)
    return np.array(pts)


def _two_sided_scene(flip_h=False):
    """Fluorescence reference and brightfield moving image of the same nuclei."""
    ref_px, mov_px = 0.5, 0.6
    ref_shape, mov_shape = (700, 700), (560, 560)
    truth = _similarity_yx(mov_px / ref_px, 10.0, 60.0, -20.0)   # moving px -> reference px
    ref_pts = _scattered(450, ref_shape, min_sep=28, seed=3)
    mov_pts = apply_affine(np.linalg.inv(truth), ref_pts)
    inside = ((mov_pts > 8) & (mov_pts < np.array(mov_shape) - 8)).all(axis=1)
    mov_pts = mov_pts[inside]
    if flip_h:
        mov_pts = apply_affine(flip_matrix(mov_shape, False, True), mov_pts)
    ref = RegImage([_dapi(ref_shape, ref_pts, radius=5.0)], FLUORESCENCE, pixel_size_um=ref_px)
    mov = RegImage([_he(mov_shape, mov_pts, radius=4.0)], BRIGHTFIELD, channel_axis=2,
                   pixel_size_um=mov_px)
    return ref, mov, truth


@pytest.mark.parametrize("flip_h", [False, True])
def test_fine_align_recovers_a_transform_from_nuclei_in_both_images(flip_h):
    ref, mov, truth = _two_sided_scene(flip_h)
    seed = _similarity_yx(1.0, 0.4, 5.0, -4.0) @ truth           # ~3 um and 0.4 deg out

    result = fine_align(ref, mov, seed, flip_h=flip_h)

    assert result.confident, result.summary()
    assert disagreement_px(result.affine_3x3_yx, truth, mov.shape_yx) * ref.pixel_size_um < 0.5


def test_fine_align_needs_the_reference_pixel_size():
    ref, mov, truth = _two_sided_scene()
    ref.pixel_size_um = None
    with pytest.raises(ValueError, match="pixel size"):
        fine_align(ref, mov, truth)
