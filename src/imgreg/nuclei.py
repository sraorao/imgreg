"""Fine registration by matching nuclei between the two images.

Adapted from PALMS (``palms.utils.nuclei_registration``), where the H&E nuclei
were matched against Xenium's own nuclear masks. Here nuclei are *detected in
both images*: haematoxylin peaks in a brightfield image, nuclear-stain peaks
(DAPI, Hoechst) in a fluorescence one. Either image may be either modality.

The fit is two passes, and both are load-bearing (measured in PALMS):

1. ``bracket_seed`` searches a grid in scale and rotation around the seed, with
   each hypothesis's translation read off a coincidence peak. A scale error
   displaces points in proportion to their distance from the centre, so no single
   width of the anneal below can see it both at the centre and the corners.
2. ``fit_nuclei_similarity`` then anneals a soft assignment (the similarity case
   of coherent point drift) from 20 um down to 1 um. Not ICP: a seed one nucleus
   spacing out makes nearest-neighbour correspondences wrong *and* mutually
   consistent, and ICP converges confidently to the wrong answer.

``enrichment`` is the number to read: how many times more moving nuclei land
within 1 um of a reference nucleus than chance would put there. About 1x means
the fit found nothing; PALMS measured 9.6x-22x on good fits and 1.0-1.8x on
deliberately wrong ones.

Detection runs at **full resolution** on both images; a coarser pixel biases every
peak, and a bias does not average away.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from imgreg.registration import (
    BRIGHTFIELD, RegImage, apply_affine, as_rgb_yxc, decompose, disagreement_px,
    flip_matrix, pick_level, plane, spatial_shape,
)

#: Brightfield nuclear scale, in microns (PALMS): the haematoxylin field is
#: smoothed by this and peaks closer than the separation are one nucleus.
_BF_SMOOTH_UM = 0.88
_BF_MIN_SEPARATION_UM = 1.64
#: Haematoxylin optical density below which a peak is not a nucleus.
_HAEM_OD_FLOOR = 0.04
#: Brightfield tiles whose darkest pixel is brighter than this fraction of full
#: scale are slide background and are skipped before the deconvolution.
_BF_BACKGROUND_FRACTION = 200.0 / 255.0

#: Fluorescence nuclear scale, in microns. A stained nucleus is a blob several
#: microns across; smoothing by ~2 um puts a single peak at its centre, which is
#: the quantity a brightfield detection or another fluorescence image agrees on.
_FL_SMOOTH_UM = 2.0
_FL_MIN_SEPARATION_UM = 4.0

#: Bracket search around the seed (fractional scale, degrees, and resolution).
BRACKET_SCALE_BAND = 0.03
BRACKET_ROTATION_BAND_DEG = 1.0
_BRACKET_SCALE_STEP = 0.0025
_BRACKET_ROTATION_STEP = 0.1
_BRACKET_SAMPLE = 2000
_BRACKET_RADIUS_UM = 60.0
_BRACKET_BIN_UM = 1.5
_TYPICAL_RADIUS_FRACTION = 0.7

#: Annealing schedule, in microns.
SIGMA_START_UM = 20.0
SIGMA_END_UM = 1.0
_SIGMA_STEPS = 10
_ITERS_PER_SIGMA = 6
#: Weight of the uniform outlier component.
_OUTLIER = 0.3
#: A moving nucleus whose nearest reference nucleus is within this is "matched".
#: Reported, never used to select.
MATCH_RADIUS_UM = 1.0
MIN_ENRICHMENT = 2.5
MIN_NUCLEI = 50


@dataclass
class NucleiAlignResult:
    """What the nuclei fit found, and how much to believe it."""

    affine_3x3_yx: np.ndarray
    n_target: int
    n_source: int
    n_matched: int
    matched_fraction: float
    median_residual_um: float
    enrichment: float
    seed_shift_um: float
    bracket_shift_um: float
    bracket_peak: float
    scale: float
    rotation_deg: float
    confident: bool = True
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Nuclei matched: {self.n_matched:,} of {self.n_source:,} moving "
            f"detections within {MATCH_RADIUS_UM:g} um "
            f"({self.matched_fraction * 100:.0f}%), against "
            f"{self.n_target:,} reference detections",
            f"Enrichment over chance: {self.enrichment:.1f}x",
            f"Median residual: {self.median_residual_um:.2f} um",
            f"Moved from the seed by: {self.seed_shift_um:.1f} um "
            f"({self.bracket_shift_um:.1f} um of it by the scale/rotation bracket)",
            f"Scale: {self.scale:.4f}",
            f"Rotation: {self.rotation_deg:.2f} deg",
        ]
        if not self.confident:
            lines.append(
                "LOW CONFIDENCE — the moving nuclei did not settle onto the "
                "reference nuclei. Check the overlay; the coarse alignment may be "
                "too far out, or the images may not show the same cells.")
        lines.extend(self.notes)
        return "\n".join(lines)


# ─── Detection ───────────────────────────────────────────────────────────────

def _full_scale(dtype) -> float:
    return float(np.iinfo(dtype).max) if np.issubdtype(dtype, np.integer) else 1.0


def hed_od(rgb) -> np.ndarray:
    """Haematoxylin, eosin and DAB optical density of an RGB tile, (Y, X, 3) float32.

    Ruifrok & Johnston colour deconvolution: the formula and matrix of skimage
    ``rgb2hed``, evaluated in float32 with OpenCV. That is several times faster,
    releases the GIL, and uses no BLAS thread pool, so it parallelises cleanly.
    Integer input is scaled by its dtype's full range, so uint8 and uint16 agree.
    """
    import cv2
    from skimage.color import hed_from_rgb

    arr = np.asarray(rgb)[..., :3]
    scale = 1.0 if np.issubdtype(arr.dtype, np.floating) else 1.0 / _full_scale(arr.dtype)
    x = np.array(arr, dtype=np.float32, order="C", copy=True)   # modified in place below
    if scale != 1.0:
        x *= np.float32(scale)
    np.maximum(x, np.float32(1e-6), out=x)
    log = cv2.log(x.reshape(-1, 1, 3))
    log *= np.float32(1.0 / np.log(1e-6))
    out = cv2.transform(log, hed_from_rgb.T.astype(np.float32)).reshape(x.shape)
    return np.maximum(out, 0, out=out)


def haematoxylin_od(rgb) -> np.ndarray:
    """Haematoxylin optical density of an RGB tile (skimage ``rgb2hed``), float32."""
    return hed_od(rgb)[..., 0]


def _parabolic(left, centre, right):
    """Offset of the vertex of the parabola through three equally spaced samples."""
    denom = left - 2.0 * centre + right
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = 0.5 * (left - right) / denom
    return np.clip(np.nan_to_num(delta), -1.0, 1.0)


def _tiled_peaks(h, w, read_tile, field_of, smooth_px, min_sep, floor, tile=2048,
                 progress=None, workers=None):
    """Sub-pixel peaks of ``field_of(tile)`` smoothed by *smooth_px*, over a tiled image.

    Tiles overlap by the smoothing support and each keeps only the peaks whose
    refined position lands in its own interior, so a nucleus on a tile boundary
    is found exactly once, with its neighbourhood intact. ``read_tile`` returns
    ``None`` for a tile that can be skipped (background).

    Tiles are independent, so they run on a thread pool (the reads, the blur and
    the maximum filter all release the GIL); results are gathered in tile order,
    so the output does not depend on the number of workers.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    from skimage.feature import peak_local_max

    pad = int(np.ceil(4 * smooth_px)) + min_sep
    coords = [(y0, x0) for y0 in range(0, h, tile) for x0 in range(0, w, tile)]

    def one(origin):
        y0, x0 = origin
        ya, yb = max(0, y0 - pad), min(h, y0 + tile + pad)
        xa, xb = max(0, x0 - pad), min(w, x0 + tile + pad)
        block = read_tile(ya, yb, xa, xb)
        if block is None:
            return None
        smooth = cv2.GaussianBlur(field_of(block), (0, 0), smooth_px)
        peaks = peak_local_max(smooth, min_distance=min_sep, threshold_abs=floor)
        if len(peaks) == 0:
            return None
        yy, xx = peaks[:, 0], peaks[:, 1]
        inner = (yy > 0) & (yy < smooth.shape[0] - 1) & (xx > 0) & (xx < smooth.shape[1] - 1)
        yy, xx = yy[inner], xx[inner]
        if len(yy) == 0:
            return None
        centre = smooth[yy, xx]
        # Sub-pixel peak from the parabola through the three samples across it
        # in each axis; without it positions are quantised to the pixel grid.
        dy = _parabolic(smooth[yy - 1, xx], centre, smooth[yy + 1, xx])
        dx = _parabolic(smooth[yy, xx - 1], centre, smooth[yy, xx + 1])
        py, px = yy + dy + ya, xx + dx + xa
        keep = ((py >= y0) & (py < min(h, y0 + tile))
                & (px >= x0) & (px < min(w, x0 + tile)))
        return np.column_stack([py[keep], px[keep], centre[keep]]) if keep.any() else None

    workers = workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    found = []
    step = max(1, len(coords) // 50)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, res in enumerate(pool.map(one, coords)):
            if res is not None:
                found.append(res)
            if progress is not None and ((i + 1) % step == 0 or i + 1 == len(coords)):
                progress(f"tile {i + 1}/{len(coords)}")
    if not found:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(found)


def detect_brightfield_nuclei(image, pixel_size_um: float, channel_axis=None,
                              od_floor: float = _HAEM_OD_FLOOR, tile: int = 2048,
                              progress=None) -> np.ndarray:
    """Nucleus positions in a brightfield (H&E, IHC) image, as (N, 3): y, x, OD.

    ``image`` is one full-resolution level (numpy or dask), read a tile at a
    time. ``pixel_size_um`` makes the smoothing and minimum separation physical.
    """
    arr = as_rgb_yxc(image, channel_axis)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    background = _BF_BACKGROUND_FRACTION * _full_scale(arr.dtype)

    def read_tile(ya, yb, xa, xb):
        block = np.asarray(arr[ya:yb, xa:xb])
        if block.size == 0 or block[..., :3].min() > background:
            return None
        return block

    return _tiled_peaks(
        h, w, read_tile, haematoxylin_od,
        smooth_px=max(_BF_SMOOTH_UM / float(pixel_size_um), 0.6),
        min_sep=max(round(_BF_MIN_SEPARATION_UM / float(pixel_size_um)), 1),
        floor=od_floor, tile=tile, progress=progress)


def fluorescence_limits(img: RegImage):
    """Normalisation limits (low, high) for the nuclear channel, from a small level.

    Taken once for the whole image so every tile is normalised identically, and
    the detection threshold: Otsu on the normalised, smoothed thumbnail (a
    nuclear stain is bimodal: nuclei against everything else), halved so faint
    nuclei are kept.
    """
    import cv2

    level = np.asarray(img.pyramid[pick_level(img.pyramid, 1024, img.channel_axis)])
    p = np.asarray(plane(level, img.channel_axis, img.channel), dtype=np.float32)
    lo, hi = np.percentile(p, (1.0, 99.8))
    norm = np.clip((p - lo) / (hi - lo + 1e-8), 0, 1)
    u8 = (cv2.GaussianBlur(norm, (0, 0), 1.0) * 255).astype(np.uint8)
    otsu, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(lo), float(hi), float(max(otsu / 255.0 * 0.5, 0.05))


def detect_fluorescence_nuclei(image, pixel_size_um: float, channel_axis=None, channel=0,
                               limits=None, tile: int = 2048, progress=None) -> np.ndarray:
    """Nucleus positions in a fluorescence image's nuclear channel, as (N, 3): y, x, level.

    ``limits`` is ``(low, high, floor)`` from :func:`fluorescence_limits`; without
    it the limits are taken from the image itself (fine for small images).
    """
    arr = plane(image, channel_axis, channel)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if limits is None:
        p = np.asarray(arr, dtype=np.float32)
        lo, hi = np.percentile(p, (1.0, 99.8))
        limits = (float(lo), float(hi), 0.2)
    lo, hi, floor = limits
    scale = 1.0 / (hi - lo + 1e-8)

    def read_tile(ya, yb, xa, xb):
        block = np.asarray(arr[ya:yb, xa:xb], dtype=np.float32)
        if block.size == 0:
            return None
        block = np.clip((block - lo) * scale, 0.0, 1.0)
        if block.max() < floor:
            return None
        return block

    return _tiled_peaks(
        h, w, read_tile, lambda b: b,
        smooth_px=max(_FL_SMOOTH_UM / float(pixel_size_um), 0.6),
        min_sep=max(round(_FL_MIN_SEPARATION_UM / float(pixel_size_um)), 1),
        floor=floor, tile=tile, progress=progress)


def detect_nuclei(img: RegImage, pixel_size_um: float, progress=None) -> np.ndarray:
    """Full-resolution nucleus detections of either modality, (N, 3)."""
    base = img.pyramid[0]
    if img.modality == BRIGHTFIELD:
        return detect_brightfield_nuclei(base, pixel_size_um, img.channel_axis,
                                         progress=progress)
    return detect_fluorescence_nuclei(base, pixel_size_um, img.channel_axis, img.channel,
                                      limits=fluorescence_limits(img), progress=progress)


# ─── The fit ─────────────────────────────────────────────────────────────────

def _weighted_similarity(src, dst, weights):
    """Weighted least-squares similarity (Umeyama), rotation only — never a reflection.

    A mirror is carried as an explicit flip, and this fit runs in the flipped
    frame; letting a reflection in here would silently undo that flip.
    """
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    mu_s = (w[:, None] * src).sum(0)
    mu_d = (w[:, None] * dst).sum(0)
    s_c, d_c = src - mu_s, dst - mu_d
    cov = (w[:, None] * d_c).T @ s_c
    u, sv, vt = np.linalg.svd(cov)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u = u.copy()
        u[:, -1] *= -1
        rot = u @ vt
        sv = sv.copy()
        sv[-1] *= -1
    var = (w[:, None] * s_c ** 2).sum()
    scale = sv.sum() / var if var > 0 else 1.0
    out = np.eye(3)
    out[:2, :2] = scale * rot
    out[:2, 2] = mu_d - scale * rot @ mu_s
    return out


def _neighbours_for(sigma_px, spacing_px):
    """How many nearest targets a source point needs to cover 3 sigma."""
    k = int(np.ceil(9.0 * np.log(2.0) * (sigma_px / max(spacing_px, 1e-6)) ** 2))
    return int(np.clip(k, 6, 64))


def bracket_seed(tree, source_yx, seed_3x3, pixel_size_um: float, image_shape_yx,
                 spacing_px: float = 1.0, scale_band: float = BRACKET_SCALE_BAND,
                 rotation_band_deg: float = BRACKET_ROTATION_BAND_DEG,
                 sample: int = _BRACKET_SAMPLE):
    """Search (scale, rotation) around a seed, translation free per hypothesis.

    Returns ``(matrix, peak)``: the best seed and how many times more nuclei
    coincide at its best translation than chance. Translation is read off the
    peak of the offset histogram, which is what makes a grid over only two
    dimensions work.
    """
    import cv2

    source = np.asarray(source_yx, dtype=np.float64)
    if len(source) > sample:
        source = source[::max(1, len(source) // sample)][:sample]
    centre = np.array([image_shape_yx[0] / 2.0, image_shape_yx[1] / 2.0])
    seed = np.asarray(seed_3x3, dtype=np.float64)
    radius_px = _BRACKET_RADIUS_UM / pixel_size_um
    bins = int(2 * _BRACKET_RADIUS_UM / _BRACKET_BIN_UM)
    span = [[-_BRACKET_RADIUS_UM, _BRACKET_RADIUS_UM]] * 2

    # Smear the peak by the displacement half a grid step produces, so the peak is
    # as wide as the grid is coarse at any section size. The moving image's
    # extent is measured in reference pixels through the seed's scale.
    seed_scale = decompose(seed)["scale"]
    half_diagonal = 0.5 * float(np.hypot(*image_shape_yx)) * seed_scale * pixel_size_um
    miss_um = 0.5 * _BRACKET_SCALE_STEP * _TYPICAL_RADIUS_FRACTION * half_diagonal
    smooth_bins = float(np.clip(miss_um / _BRACKET_BIN_UM, 1.0, 12.0))

    def candidate(d_scale, d_deg):
        t = np.radians(d_deg)
        a = np.eye(3)
        a[:2, :2] = (1 + d_scale) * np.array([[np.cos(t), np.sin(t)],
                                              [-np.sin(t), np.cos(t)]])
        a[:2, 2] = centre - a[:2, :2] @ centre
        return seed @ a

    neighbours = int(np.clip(2 * np.log(2.0) * (radius_px / max(spacing_px, 1e-6)) ** 2,
                             16, 256))

    def score(matrix):
        moved = apply_affine(matrix, source)
        dist, idx = tree.query(moved, k=neighbours, workers=-1)
        inside = dist < radius_px
        if not inside.any():
            return -1.0, (0.0, 0.0)
        offsets = (tree.data[idx] - moved[:, None, :])[inside] * pixel_size_um
        hist, _, _ = np.histogram2d(offsets[:, 0], offsets[:, 1], bins=bins, range=span)
        hist = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), smooth_bins)
        chance = len(offsets) * _BRACKET_BIN_UM ** 2 / (np.pi * _BRACKET_RADIUS_UM ** 2)
        peak = np.unravel_index(int(np.argmax(hist)), hist.shape)
        shift = (-_BRACKET_RADIUS_UM + (peak[0] + 0.5) * _BRACKET_BIN_UM,
                 -_BRACKET_RADIUS_UM + (peak[1] + 0.5) * _BRACKET_BIN_UM)
        return float(hist[peak] / max(chance, 1e-12)), shift

    scales = np.arange(-scale_band, scale_band + 1e-9, _BRACKET_SCALE_STEP)
    degrees = np.arange(-rotation_band_deg, rotation_band_deg + 1e-9, _BRACKET_ROTATION_STEP)
    best = (-1.0, 0.0, 0.0, (0.0, 0.0))
    for d_scale in scales:
        for d_deg in degrees:
            peak, shift = score(candidate(d_scale, d_deg))
            if peak > best[0]:
                best = (peak, float(d_scale), float(d_deg), shift)

    peak, d_scale, d_deg, shift = best
    matrix = candidate(d_scale, d_deg).copy()
    matrix[:2, 2] += np.asarray(shift) / pixel_size_um
    return matrix, peak


def _seed_shift_um(fitted, seed, image_shape_yx, pixel_size_um):
    return disagreement_px(fitted, seed, image_shape_yx) * pixel_size_um


def fit_nuclei_similarity(target_yx, source_yx, seed_3x3, pixel_size_um: float,
                          sigma_start_um: float = SIGMA_START_UM,
                          sigma_end_um: float = SIGMA_END_UM,
                          steps: int = _SIGMA_STEPS, iters: int = _ITERS_PER_SIGMA,
                          image_shape_yx=None, bracket: bool = True,
                          progress=None) -> NucleiAlignResult:
    """Fit the similarity that puts *source_yx* (moving) onto *target_yx* (reference).

    Both point sets are in the frames the seed maps between: moving pixels
    (already flipped, if the image is) and reference pixels. ``pixel_size_um`` is
    the reference pixel size, the frame every reported distance is in.
    """
    from scipy.spatial import cKDTree

    target = np.asarray(target_yx, dtype=np.float64)
    source = np.asarray(source_yx, dtype=np.float64)
    if len(target) < MIN_NUCLEI or len(source) < MIN_NUCLEI:
        raise ValueError(
            f"not enough nuclei to register — {len(source)} in the moving image, "
            f"{len(target)} in the reference (need {MIN_NUCLEI} in each)")

    tree = cKDTree(target)
    sample = target if len(target) <= 20000 else target[
        np.linspace(0, len(target) - 1, 20000).astype(int)]
    spacing_px = float(np.median(tree.query(sample, k=2, workers=-1)[0][:, 1]))

    seed = np.asarray(seed_3x3, dtype=np.float64)
    if image_shape_yx is None:
        image_shape_yx = (float(source[:, 0].max()), float(source[:, 1].max()))
    bracket_peak = 0.0
    bracket_shift = 0.0
    if bracket:
        if progress is not None:
            progress("scale/rotation bracket")
        bracketed, bracket_peak = bracket_seed(
            tree, source, seed, pixel_size_um, image_shape_yx, spacing_px)
        bracket_shift = _seed_shift_um(bracketed, seed, image_shape_yx, pixel_size_um)
        seed = bracketed

    affine = seed.copy()
    sigmas = np.geomspace(sigma_start_um / pixel_size_um, sigma_end_um / pixel_size_um, steps)
    for i, sigma in enumerate(sigmas):
        if progress is not None:
            progress(f"anneal {i + 1}/{len(sigmas)} (sigma {sigma * pixel_size_um:.1f} um)")
        k = _neighbours_for(sigma, spacing_px)
        floor = _OUTLIER * k * np.exp(-4.5)
        for _ in range(iters):
            moved = apply_affine(affine, source)
            dist, idx = tree.query(moved, k=k, workers=-1)
            weight = np.exp(-0.5 * (dist / sigma) ** 2)
            total = weight.sum(axis=1)
            # A point with no neighbour in reach is pulled toward *itself* (no
            # force); dividing by an epsilon would put its target at the origin
            # and can collapse the whole cloud there.
            live = total > 1e-12
            virtual = np.where(
                live[:, None],
                (weight[:, :, None] * target[idx]).sum(axis=1)
                / np.where(live, total, 1.0)[:, None],
                moved)
            confidence = total / (total + floor)
            affine = _weighted_similarity(source, virtual, confidence + 1e-9)

    moved = apply_affine(affine, source)
    dist, _ = tree.query(moved, workers=-1)
    dist_um = dist * pixel_size_um
    matched = dist_um < MATCH_RADIUS_UM
    n_matched = int(matched.sum())

    # Chance is divided out rather than assumed small: for a Poisson target field
    # the probability that an unrelated point has a target within r is
    # 1 - exp(-lambda pi r^2).
    lam = np.log(2.0) / (np.pi * spacing_px ** 2)
    chance = 1.0 - np.exp(-lam * np.pi * (MATCH_RADIUS_UM / pixel_size_um) ** 2)
    enrichment = float((n_matched / len(source)) / chance) if chance > 0 else float("inf")

    shift = _seed_shift_um(affine, np.asarray(seed_3x3, dtype=np.float64),
                           image_shape_yx, pixel_size_um)
    notes = []
    if n_matched < 200:
        notes.append(f"Only {n_matched} nuclei matched; the fit rests on very few.")
    d = decompose(affine)
    return NucleiAlignResult(
        affine_3x3_yx=affine,
        n_target=len(target), n_source=len(source), n_matched=n_matched,
        matched_fraction=n_matched / len(source),
        median_residual_um=float(np.median(dist_um[matched])) if n_matched else float("nan"),
        enrichment=enrichment, seed_shift_um=shift,
        bracket_shift_um=bracket_shift, bracket_peak=bracket_peak,
        scale=d["scale"], rotation_deg=d["rotation_deg"],
        confident=bool(enrichment >= MIN_ENRICHMENT and n_matched >= 200),
        notes=notes,
    )


# ─── Orchestration ───────────────────────────────────────────────────────────

def fine_align(ref: RegImage, mov: RegImage, seed_3x3, flip_v=False, flip_h=False,
               progress=None) -> NucleiAlignResult:
    """Refine *seed_3x3* (flipped moving px -> reference px) from nuclei in both images.

    The reference pixel size is required: it is the frame every physical
    constant of the fit is stated in. The moving pixel size falls back to the
    seed's scale times the reference's when the file declares none (the seed
    measures exactly that ratio).
    """
    if not ref.pixel_size_um:
        raise ValueError(
            "fine align needs the reference image's pixel size (um/px); "
            "set it in the Images panel")
    seed = np.asarray(seed_3x3, dtype=np.float64)
    mov_px = mov.pixel_size_um or decompose(seed)["scale"] * ref.pixel_size_um

    def _stage(prefix):
        if progress is None:
            return None
        return lambda msg: progress(f"{prefix}: {msg}")

    ref_found = detect_nuclei(ref, ref.pixel_size_um, progress=_stage("reference nuclei"))
    mov_found = detect_nuclei(mov, mov_px, progress=_stage("moving nuclei"))
    mov_shape = spatial_shape(mov.pyramid[0], mov.channel_axis)
    source = mov_found[:, :2]
    if flip_v or flip_h:
        # Detection ran on the unflipped image; relabel the points into the
        # flipped frame (a flip is a renaming of coordinates).
        source = apply_affine(flip_matrix(mov_shape, flip_v, flip_h), source)
    return fit_nuclei_similarity(
        ref_found[:, :2], source, seed, pixel_size_um=ref.pixel_size_um,
        image_shape_yx=mov_shape, progress=_stage("fit"))
