"""Registration math: flips, coarse alignment, and landmark fits.

Adapted from PALMS (``palms.utils.registration``), with the Xenium/H&E specifics
generalised to a *reference* image and a *moving* image, either of which may be
brightfield (RGB) or fluorescence (one or more channels).

Conventions
-----------
- Every matrix here is a 3x3 homogeneous affine in napari's **(y, x)** order.
- Registration affines map **full-resolution moving pixels to full-resolution
  reference pixels**.
- **The frame rule** (from PALMS): coarse and fine affines map the *flipped*
  moving frame. The transform actually applied to the moving image is
  ``fit @ flip_matrix(...)``. A reflection found by the coarse search is handed
  back as a request to toggle the horizontal flip, never baked into the matrix,
  because a similarity fit (landmarks, nuclei) cannot represent a reflection and
  would silently discard it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

BRIGHTFIELD = "brightfield"
FLUORESCENCE = "fluorescence"
MODALITIES = (BRIGHTFIELD, FLUORESCENCE)

_P_SWAP = np.array([[0, 1, 0],
                    [1, 0, 0],
                    [0, 0, 1]], dtype=np.float64)


@dataclass
class RegImage:
    """What the registration functions need to know about one image.

    ``pyramid`` is a list of arrays (numpy or dask), finest first, each laid out
    as (Y, X), (Y, X, C) or (C, Y, X) with ``channel_axis`` saying which.
    ``channel`` is the nuclear channel used for fluorescence (DAPI, Hoechst).
    """

    pyramid: list
    modality: str = BRIGHTFIELD
    channel_axis: int | None = None
    channel: int = 0
    pixel_size_um: float | None = None

    @property
    def shape_yx(self) -> tuple[int, int]:
        return spatial_shape(self.pyramid[0], self.channel_axis)


# OpenCV runs single-threaded, set once here and never toggled. The coarse search
# and the nuclei bracket make thousands of calls on arrays a few hundred pixels
# across, where OpenCV's pool costs more than it saves (measured 64 ms per coarse
# hypothesis with the default 40 threads on a loaded machine, 6.6 ms with one).
# It is not toggled per call because changing the pool size from napari's
# recycled worker threads was followed by intermittent native aborts; the
# large-array work (nuclei detection, export) is parallelised over tiles instead.
cv2.setNumThreads(1)


def spatial_shape(level, channel_axis) -> tuple[int, int]:
    shape = list(level.shape)
    if channel_axis is not None:
        del shape[channel_axis]
    return int(shape[0]), int(shape[1])


# ─── Flips and small matrix helpers ──────────────────────────────────────────

def flip_matrix(shape_yx, flip_v: bool, flip_h: bool) -> np.ndarray:
    """The (y, x) affine taking unflipped moving pixels into the flipped frame.

    The one definition of the flip. It is an involution: applying it twice is
    the identity, so the same matrix converts in both directions.
    """
    h, w = float(shape_yx[0]), float(shape_yx[1])
    m = np.eye(3)
    if flip_v:
        m = np.array([[-1, 0, h - 1], [0, 1, 0], [0, 0, 1]], dtype=np.float64) @ m
    if flip_h:
        m = np.array([[1, 0, 0], [0, -1, w - 1], [0, 0, 1]], dtype=np.float64) @ m
    return m


def apply_affine(m_yx, pts_yx) -> np.ndarray:
    """Map (N, 2) points through a 3x3 homogeneous matrix, both in (y, x)."""
    pts = np.asarray(pts_yx, dtype=np.float64).reshape(-1, 2)
    return (np.asarray(m_yx, dtype=np.float64)
            @ np.hstack([pts, np.ones((len(pts), 1))]).T).T[:, :2]


def to_xy(m_yx) -> np.ndarray:
    """A (y, x) affine expressed in (x, y) order, and vice versa."""
    return _P_SWAP @ np.asarray(m_yx, dtype=np.float64) @ _P_SWAP


def decompose(m_yx) -> dict:
    """Scale, rotation and translation of a (near-)similarity, read in (y, x).

    The rotation comes off the *top* row: the (y, x) swap turns an (x, y)
    rotation by theta into ``[[s cos, s sin], [-s sin, s cos]]``.
    """
    m = np.asarray(m_yx, dtype=np.float64)
    a = m[:2, :2]
    return {
        "scale": float(np.sqrt(abs(np.linalg.det(a)))),
        "rotation_deg": float(np.degrees(np.arctan2(m[0, 1], m[0, 0]))),
        "translation_yx": m[:2, 2].tolist(),
        "mirrored": bool(np.linalg.det(a) < 0),
    }


def disagreement_px(a_yx, b_yx, shape_yx, grid: int = 20) -> float:
    """Mean distance between where two transforms put a grid over an image."""
    h, w = shape_yx
    gy, gx = np.meshgrid(np.linspace(0, h, grid), np.linspace(0, w, grid), indexing="ij")
    pts = np.column_stack([gy.ravel(), gx.ravel()])
    return float(np.linalg.norm(apply_affine(a_yx, pts) - apply_affine(b_yx, pts), axis=1).mean())


# ─── Pyramid levels and layouts ──────────────────────────────────────────────

def pick_level(pyramid, min_long_side=384, channel_axis=None):
    """Index of the smallest level whose longest spatial side is >= *min_long_side*.

    Chosen by size, not by position: the bottom of a pyramid is however many
    levels the file happens to carry, so taking ``pyramid[-1]`` aligns the same
    slide at different resolutions depending on how it was saved.
    """
    best = 0
    for i, level in enumerate(pyramid):
        long_side = max(spatial_shape(level, channel_axis))
        if long_side >= min_long_side and np.prod(level.shape) <= np.prod(pyramid[best].shape):
            best = i
    return best


def as_rgb_yxc(image, channel_axis=None):
    """A brightfield level as (Y, X, C), whatever layout it arrived in. Lazy in, lazy out."""
    ndim = getattr(image, "ndim", None)
    if ndim != 3:
        return image
    if channel_axis is None:
        shape = tuple(image.shape)
        channel_axis = 0 if (shape[0] in (3, 4) and shape[-1] not in (3, 4)) else 2
    if channel_axis == 2:
        return image
    import dask.array as da

    move = da.moveaxis if isinstance(image, da.Array) else np.moveaxis
    return move(image, channel_axis, -1)


def plane(level, channel_axis, channel):
    """One channel of a level as a 2-D array (a 2-D level passes through)."""
    if channel_axis is None:
        return level
    channel = min(int(channel), level.shape[channel_axis] - 1)
    return np.take(level, channel, axis=channel_axis) if isinstance(level, np.ndarray) \
        else level[(slice(None),) * channel_axis + (channel,)]


# ─── Tissue masks ────────────────────────────────────────────────────────────

def _normalise_u8(image, lo_pct=1.0, hi_pct=99.5):
    """Percentile-stretch any 2-D array to uint8."""
    a = np.asarray(image).astype(np.float32)
    lo, hi = np.percentile(a, (lo_pct, hi_pct))
    return np.clip((a - lo) / (hi - lo + 1e-8) * 255, 0, 255).astype(np.uint8)


def extract_tissue_mask(image_gray, blur_ksize=5, open_ksize=5, close_ksize=5,
                        min_area_ratio=0.01, method="otsu", outline=False,
                        outline_sigma=6):
    """Binary tissue mask (uint8, 255 = tissue) by thresholding and cleanup.

    ``method`` matters: Otsu splits at the valley between the two largest modes,
    right for a brightfield saturation image (glass vs stain) and wrong for a
    fluorescence image whose two modes are *both* tissue. The triangle threshold
    anchors on the single background peak and is the one to use there.
    """
    if blur_ksize > 0:
        ksize = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        blurred = cv2.medianBlur(image_gray, ksize)
    else:
        blurred = image_gray

    if method == "triangle":
        flag = cv2.THRESH_TRIANGLE
    elif method == "otsu":
        flag = cv2.THRESH_OTSU
    else:
        raise ValueError(f"unknown threshold method {method!r}")
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + flag)

    if open_ksize >= 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * open_ksize + 1, 2 * open_ksize + 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if close_ksize >= 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * close_ksize + 1, 2 * close_ksize + 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if min_area_ratio > 0:
        min_area = int(mask.shape[0] * mask.shape[1] * min_area_ratio)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n_labels):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                mask[labels == i] = 0

    if outline:
        mask = _filled_outline(mask, outline_sigma)
    return mask


def _filled_outline(mask, sigma=6):
    """Smooth a binary mask, keep its largest component, and fill it."""
    if sigma > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigma)
        mask = ((mask > 127).astype(np.uint8)) * 255
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n_labels > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(labels == keep, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return filled


def tissue_mask_brightfield(image_rgb, outline=True):
    """Tissue mask of an RGB brightfield image from HSV saturation (Otsu).

    ``outline=True`` keeps only the largest piece, filled; ``False`` keeps every
    piece of tissue as thresholded.
    """
    rgb = np.asarray(as_rgb_yxc(image_rgb))
    if rgb.ndim == 2:
        # Grayscale brightfield: tissue is darker than glass.
        return extract_tissue_mask(255 - _normalise_u8(rgb), method="otsu", outline=outline)
    if rgb.shape[-1] not in (3, 4):
        raise ValueError(
            f"a brightfield tissue mask needs an RGB(A) image; got shape {rgb.shape}")
    rgb = np.ascontiguousarray(rgb[..., :3])
    if rgb.dtype != np.uint8:
        rgb = np.stack([_normalise_u8(rgb[..., i]) for i in range(3)], axis=-1)
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    return extract_tissue_mask(saturation, method="otsu", outline=outline)


def tissue_mask_fluorescence(image, channel_axis=None, outline=True):
    """Tissue mask of a fluorescence image: max projection, triangle threshold."""
    arr = np.asarray(image)
    if channel_axis is not None:
        arr = arr.max(axis=channel_axis)
    return extract_tissue_mask(_normalise_u8(arr), method="triangle", outline=outline)


def mask_area_scale(target_mask, source_mask, target_downsample=1.0, source_downsample=1.0):
    """Scale (source px -> target px) implied by two tissue-outline areas."""
    src_area = float((np.asarray(source_mask) > 0).sum())
    tgt_area = float((np.asarray(target_mask) > 0).sum())
    if src_area <= 0 or tgt_area <= 0:
        raise ValueError("cannot estimate scale — one tissue mask is empty")
    return np.sqrt(tgt_area / src_area) * target_downsample / source_downsample


# ─── Nuclear-density fields ──────────────────────────────────────────────────
#
# Coarse alignment scores these, not the binary masks. A tissue outline says
# nothing when tissue fills both frames (every crop looks like that); blurred
# nuclear density still carries the internal architecture.

def nuclear_density_fluorescence(image_2d):
    """Nuclear density from a nuclear-stain plane (DAPI, Hoechst) as a 0-1 field."""
    return _normalise_u8(np.asarray(image_2d)).astype(np.float32) / 255.0


def nuclear_density_brightfield(image_rgb):
    """Haematoxylin density from a brightfield image as a 0-1 field.

    ``1 - green`` is a serviceable haematoxylin proxy: haematoxylin absorbs most
    strongly in green. Full colour deconvolution buys nothing at the few hundred
    pixels across that the coarse search works at.
    """
    rgb = np.asarray(as_rgb_yxc(image_rgb))
    if rgb.ndim == 3 and rgb.shape[-1] in (3, 4):
        green = rgb[..., 1]
    else:
        green = np.squeeze(rgb)
    if green.ndim != 2:
        raise ValueError(
            f"haematoxylin density needs an RGB(A) or grayscale image; got shape {rgb.shape}")
    if green.dtype == np.uint8:
        return 1.0 - green.astype(np.float32) / 255.0
    return 1.0 - _normalise_u8(green).astype(np.float32) / 255.0


def density_field(level, modality, channel_axis=None, channel=0):
    """The field coarse alignment compares, for one level of either modality."""
    if modality == BRIGHTFIELD:
        arr = np.asarray(as_rgb_yxc(level, channel_axis) if channel_axis is not None
                         else level)
        return nuclear_density_brightfield(arr)
    return nuclear_density_fluorescence(np.asarray(plane(level, channel_axis, channel)))


def tissue_mask(level, modality, channel_axis=None, outline=True):
    if modality == BRIGHTFIELD:
        arr = np.asarray(as_rgb_yxc(level, channel_axis) if channel_axis is not None
                         else level)
        return tissue_mask_brightfield(arr, outline=outline)
    return tissue_mask_fluorescence(level, channel_axis, outline=outline)


# ─── Coarse alignment ────────────────────────────────────────────────────────

#: How far to search around a scale prior, by where the prior came from. A
#: declared pixel size is a measurement; a tissue-area ratio is an estimate.
#: The scale is still searched with a metadata prior because scale and rotation
#: errors trade off. A band of 0 holds the scale fixed.
SCALE_BAND_FOR = {"metadata": 0.05, "tissue-area": 0.25, "unknown": 0.75}

#: Below this NCC the match is not worth presenting as confident, and it must
#: beat the best *materially different* orientation by MIN_COARSE_MARGIN or the
#: search found a tie. Measured in PALMS: unrelated images score 0.24-0.34 with
#: margins 0.04-0.08; real pairs 0.49-0.78 with margins 0.12-0.20.
MIN_COARSE_SCORE = 0.40
MIN_COARSE_MARGIN = 0.10
_MIN_VALID_FRACTION = 0.15
_DISTINCT_ANGLE_DEG = 20.0
_GLOBAL_BUDGET = 2600
_SEARCH_LONG_SIDE = 256
_REFINE_LONG_SIDE = 512
#: Smoothing at the working resolution, in working pixels.
_WORK_SIGMA = 1.0


@dataclass
class CoarseAlignResult:
    """What the coarse search found, and how much to believe it."""

    affine_3x3_yx: np.ndarray
    score: float
    runner_up_score: float
    scale: float
    rotation_deg: float
    mirrored: bool
    margin: float = float("inf")
    scale_source: str = "search"
    confident: bool = True
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Match score: {self.score:.3f} "
            f"(next distinct orientation {self.runner_up_score:.3f}, "
            f"margin {self.margin:.3f})",
            f"Scale: {self.scale:.4f}  (prior from {self.scale_source})",
            f"Rotation: {self.rotation_deg:.2f} deg",
            f"Mirrored: {'yes' if self.mirrored else 'no'}",
        ]
        if not self.confident:
            lines.append(
                "LOW CONFIDENCE — the images may not be distinctive enough to "
                "align automatically. Check the overlay before placing landmarks.")
        lines.extend(self.notes)
        return "\n".join(lines)


def _rescale_field(fld, long_side):
    """Downscale a float field so its longest side is ~*long_side*.

    Returns ``(small, fx, fy)`` with ``x_original = x_small * fx``. The size is
    rounded to one ``cv2.phaseCorrelate`` likes (a prime dimension is its worst
    case).
    """
    h, w = fld.shape[:2]
    factor = max(h, w) / float(long_side)
    if factor <= 1.0:
        return np.ascontiguousarray(fld, dtype=np.float32), 1.0, 1.0
    size = (cv2.getOptimalDFTSize(max(int(round(w / factor)), 1)),
            cv2.getOptimalDFTSize(max(int(round(h / factor)), 1)))
    small = cv2.resize(fld, size, interpolation=cv2.INTER_AREA)
    return (np.ascontiguousarray(small, dtype=np.float32),
            w / float(small.shape[1]), h / float(small.shape[0]))


def _nearest_similarity(M_xy, about_xy):
    """The closest scaled rotation (or reflection) to *M_xy*, fixing *about_xy*."""
    A = np.asarray(M_xy, dtype=np.float64)[:2, :2]
    U, S, Vt = np.linalg.svd(A)
    A2 = float(S.mean()) * (U @ Vt)
    c = np.asarray(about_xy, dtype=np.float64)
    t = np.asarray(M_xy, dtype=np.float64)[:2, 2]
    out = np.eye(3)
    out[:2, :2] = A2
    out[:2, 2] = A @ c + t - A2 @ c
    return out


def _ncc(a, b, valid):
    a = a[valid]
    b = b[valid]
    if a.size < 100:
        return -1.0
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else -1.0


class _Candidate:
    """One (scale, rotation, mirror) hypothesis, scored on a pair of fields."""

    __slots__ = ("target", "source", "ones", "shape", "src_centre", "tgt_centre", "mirror_xy")

    def __init__(self, target, source):
        self.target = target
        self.source = source
        self.ones = np.ones_like(source, dtype=np.float32)
        self.shape = target.shape
        sh, sw = source.shape
        h, w = target.shape
        self.src_centre = (sw / 2.0, sh / 2.0)
        self.tgt_centre = (w / 2.0, h / 2.0)
        self.mirror_xy = np.array([[-1.0, 0.0, sw - 1.0],
                                   [0.0, 1.0, 0.0],
                                   [0.0, 0.0, 1.0]])

    def matrix(self, scale, deg, mirror):
        t = np.radians(deg)
        c, s = scale * np.cos(t), scale * np.sin(t)
        M = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        if mirror:
            M = M @ self.mirror_xy
        scx, scy = self.src_centre
        cx = M[0, 0] * scx + M[0, 1] * scy + M[0, 2]
        cy = M[1, 0] * scx + M[1, 1] * scy + M[1, 2]
        M[0, 2] += self.tgt_centre[0] - cx
        M[1, 2] += self.tgt_centre[1] - cy
        return M

    def _warp(self, M):
        h, w = self.shape
        warped = cv2.warpAffine(self.source, M[:2, :], (w, h), flags=cv2.INTER_LINEAR)
        valid = cv2.warpAffine(self.ones, M[:2, :], (w, h), flags=cv2.INTER_NEAREST) > 0.5
        return warped, valid

    def score(self, M, align_translation=True):
        """Score *M*, optionally letting phase correlation choose the translation."""
        warped, valid = self._warp(M)
        if valid.mean() < _MIN_VALID_FRACTION:
            return -1.0, M
        if align_translation:
            shift, _ = cv2.phaseCorrelate(
                np.ascontiguousarray(self.target * valid),
                np.ascontiguousarray(warped * valid))
            M = M.copy()
            M[0, 2] -= shift[0]
            M[1, 2] -= shift[1]
            warped, valid = self._warp(M)
            if valid.mean() < _MIN_VALID_FRACTION:
                return -1.0, M
        return _ncc(self.target, warped, valid), M


def _search(cand, scales, degrees, mirrors, progress=None):
    """Score a (scale x rotation x mirror) grid, best first."""
    out = []
    total = len(mirrors) * len(scales)
    done = 0
    for mirror in mirrors:
        for scale in scales:
            for deg in degrees:
                score, M = cand.score(cand.matrix(scale, deg, mirror))
                if score > -1.0:
                    out.append((score, float(scale), float(deg), bool(mirror), M))
            done += 1
            if progress is not None:
                progress(f"global search {done}/{total}")
    out.sort(key=lambda r: -r[0])
    return out


def _polish(cand, scale0, deg0, mirror, step, spacing, rounds=3):
    """Coordinate descent on (rotation, scale), halving the window each round."""
    best_score, best_M = cand.score(cand.matrix(scale0, deg0, mirror))
    best_scale, best_deg = scale0, deg0
    for _ in range(rounds):
        for deg in np.arange(best_deg - 1.5 * step, best_deg + 1.5 * step + 1e-9, step / 8.0):
            score, M = cand.score(cand.matrix(best_scale, deg, mirror))
            if score > best_score:
                best_score, best_deg, best_M = score, float(deg), M
        for scale in np.geomspace(best_scale / spacing, best_scale * spacing, 9):
            score, M = cand.score(cand.matrix(scale, best_deg, mirror))
            if score > best_score:
                best_score, best_scale, best_M = score, float(scale), M
        step, spacing = step / 2.0, spacing ** 0.5
    return best_score, best_scale, best_deg, mirror, best_M


def _angle_gap(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _distinct_top(ranked, k, gap=_DISTINCT_ANGLE_DEG):
    kept = []
    for row in ranked:
        if all(row[3] != o[3] or _angle_gap(row[2], o[2]) >= gap for o in kept):
            kept.append(row)
        if len(kept) >= k:
            break
    return kept


def compute_coarse_affine(target_field, source_field,
                          target_downsample=1.0, source_downsample=1.0,
                          scale_prior=None, scale_band=0.25, n_scales=7,
                          rotation_step=2.0, mirror=True, refine=True,
                          scale_source="search", source_shape_yx=None,
                          progress=None):
    """Find the similarity that best overlays *source* (moving) on *target* (reference).

    Scores the normalised cross-correlation of blurred nuclear density over a
    global search in scale, rotation and (optionally) reflection, with the
    translation of every hypothesis taken from phase correlation; then polishes
    the best distinct orientations by coordinate descent, and the winner again at
    twice the resolution.

    ``target_downsample`` / ``source_downsample`` are full_res / thumbnail for
    each field, so the result applies to full-resolution pixels. ``scale_prior``
    is the expected full-resolution scale (moving px -> reference px).

    Returns a :class:`CoarseAlignResult` whose ``affine_3x3_yx`` maps
    full-resolution moving pixels to reference pixels in (y, x). **When
    ``mirrored`` is true it maps the horizontally flipped moving image**; the
    caller composes it with that flip (see the module docstring).
    """
    target = np.ascontiguousarray(np.asarray(target_field, dtype=np.float32))
    source = np.ascontiguousarray(np.asarray(source_field, dtype=np.float32))
    if target.ndim != 2 or source.ndim != 2:
        raise ValueError("coarse alignment needs two 2-D density fields")

    notes = []
    if scale_prior is None:
        thumb_prior = 1.0
        scale_band = max(scale_band, 0.75)
        scale_source = "unknown"
        notes.append("No scale prior was available; the scale was searched blind.")
    else:
        thumb_prior = float(scale_prior) * source_downsample / target_downsample

    mirrors = (False, True) if mirror else (False,)
    fixed_scale = scale_band <= 0

    def _tier(long_side):
        t, ftx, fty = _rescale_field(target, long_side)
        s, fsx, fsy = _rescale_field(source, long_side)
        return (_Candidate(cv2.GaussianBlur(t, (0, 0), _WORK_SIGMA),
                           cv2.GaussianBlur(s, (0, 0), _WORK_SIGMA)),
                (ftx, fty), (fsx, fsy), np.sqrt(fsx * fsy) / np.sqrt(ftx * fty))

    thumb_scales = (np.array([thumb_prior]) if fixed_scale else
                    np.geomspace(thumb_prior / (1 + scale_band),
                                 thumb_prior * (1 + scale_band), n_scales))
    step = max(rotation_step, 360.0 * len(thumb_scales) * len(mirrors) / _GLOBAL_BUDGET)

    # Global pass over the *joint* (scale, rotation) grid: the two are coupled.
    cand, tfac, sfac, to_work = _tier(_SEARCH_LONG_SIDE)
    ranked = _search(cand, thumb_scales * to_work, np.arange(-180.0, 180.0, step), mirrors,
                     progress=progress)
    if not ranked:
        raise ValueError("coarse alignment found no usable overlap between the images")

    best = ranked[0]
    runner_up = next((r[0] for r in ranked[1:]
                      if r[3] != best[3] or _angle_gap(r[2], best[2]) >= _DISTINCT_ANGLE_DEG),
                     -1.0)
    margin = best[0] - runner_up if runner_up > -1.0 else float("inf")
    seeds = _distinct_top(ranked, 5)
    score, scale_work, deg_work, mir_work, M_work = best

    if refine:
        if progress is not None:
            progress("polishing the best orientations")
        spacing = 1.0 if fixed_scale or len(thumb_scales) < 2 else float(
            (thumb_scales[-1] / thumb_scales[0]) ** (1.0 / (len(thumb_scales) - 1)))
        polished = [_polish(cand, sc, deg, mir, step, spacing) for _, sc, deg, mir, _ in seeds]
        polished.sort(key=lambda r: -r[0])
        score, scale_work, deg_work, mir_work, M_work = polished[0]

        cand2, tfac2, sfac2, to_work2 = _tier(_REFINE_LONG_SIDE)
        if cand2.target.shape != cand.target.shape:
            if progress is not None:
                progress("refining at higher resolution")
            score, scale_work, deg_work, mir_work, M_work = _polish(
                cand2, scale_work / to_work * to_work2, deg_work, mir_work,
                step / 4.0, spacing ** 0.25, rounds=2)
            tfac, sfac, to_work = tfac2, sfac2, to_work2

    # working space -> thumbnail space -> full resolution -> napari (y, x)
    M_thumb_xy = (np.diag([tfac[0], tfac[1], 1.0]) @ M_work
                  @ np.diag([1.0 / sfac[0], 1.0 / sfac[1], 1.0]))
    M_full_xy = (np.diag([target_downsample, target_downsample, 1.0]) @ M_thumb_xy
                 @ np.diag([1.0 / source_downsample, 1.0 / source_downsample, 1.0]))
    M_full_xy = _nearest_similarity(
        M_full_xy,
        (source.shape[1] * source_downsample / 2.0, source.shape[0] * source_downsample / 2.0))

    if mir_work:
        # Hand back the transform of the *flipped* image; the caller composes it
        # with the same full-resolution flip.
        if source_shape_yx is None:
            source_shape_yx = (source.shape[0] * source_downsample,
                               source.shape[1] * source_downsample)
        full_w = float(source_shape_yx[1])
        flip_full_xy = np.array([[-1.0, 0.0, full_w - 1.0],
                                 [0.0, 1.0, 0.0],
                                 [0.0, 0.0, 1.0]])
        M_full_xy = M_full_xy @ np.linalg.inv(flip_full_xy)

    affine_3x3_yx = _P_SWAP @ M_full_xy @ _P_SWAP
    full_scale = float(np.hypot(affine_3x3_yx[0, 0], affine_3x3_yx[0, 1]))
    rotation = float(np.degrees(np.arctan2(affine_3x3_yx[0, 1], affine_3x3_yx[0, 0])))
    confident = bool(score >= MIN_COARSE_SCORE and margin >= MIN_COARSE_MARGIN)

    return CoarseAlignResult(
        affine_3x3_yx=affine_3x3_yx, score=float(score), runner_up_score=float(runner_up),
        scale=full_scale, rotation_deg=rotation, mirrored=bool(mir_work),
        margin=float(margin), scale_source=scale_source, confident=confident, notes=notes,
    )


def _thumbnail(img: RegImage, min_long_side=384):
    level = img.pyramid[pick_level(img.pyramid, min_long_side, img.channel_axis)]
    return np.asarray(level)


def coarse_align(ref: RegImage, mov: RegImage, flip_v=False, flip_h=False,
                 progress=None) -> CoarseAlignResult:
    """Coarse-align *mov* onto *ref*, in the frame of *mov* flipped as given.

    The scale prior is the ratio of declared pixel sizes when both images have
    one, and the ratio of tissue-outline areas otherwise; the width of the scale
    search follows from which it was.
    """
    inputs = coarse_inputs(ref, mov, flip_v, flip_h)
    return compute_coarse_affine(
        inputs["target_field"], inputs["source_field"],
        target_downsample=inputs["target_downsample"],
        source_downsample=inputs["source_downsample"],
        scale_prior=inputs["scale_prior"], scale_band=SCALE_BAND_FOR[inputs["scale_source"]],
        scale_source=inputs["scale_source"], source_shape_yx=inputs["source_shape_yx"],
        progress=progress,
    )


def coarse_inputs(ref: RegImage, mov: RegImage, flip_v=False, flip_h=False) -> dict:
    """Everything :func:`compute_coarse_affine` is given by :func:`coarse_align`.

    Separate so the exact fields and priors can be inspected, saved, or handed
    to another implementation for comparison.
    """
    ref_thumb = _thumbnail(ref)
    mov_thumb = _thumbnail(mov)
    ref_full = ref.shape_yx
    mov_full = mov.shape_yx
    target_ds = ref_full[0] / spatial_shape(ref_thumb, ref.channel_axis)[0]
    source_ds = mov_full[0] / spatial_shape(mov_thumb, mov.channel_axis)[0]

    target_field = density_field(ref_thumb, ref.modality, ref.channel_axis, ref.channel)
    source_field = density_field(mov_thumb, mov.modality, mov.channel_axis, mov.channel)
    # The fit happens in the frame the resulting affine is composed with.
    if flip_v:
        source_field = source_field[::-1]
    if flip_h:
        source_field = source_field[:, ::-1]
    source_field = np.ascontiguousarray(source_field)

    if ref.pixel_size_um and mov.pixel_size_um:
        scale_prior, scale_source = mov.pixel_size_um / ref.pixel_size_um, "metadata"
    else:
        try:
            ref_mask = tissue_mask(ref_thumb, ref.modality, ref.channel_axis)
            mov_mask = tissue_mask(mov_thumb, mov.modality, mov.channel_axis)
            scale_prior = mask_area_scale(ref_mask, mov_mask, target_ds, source_ds)
            scale_source = "tissue-area"
        except ValueError:
            scale_prior, scale_source = None, "unknown"

    return {
        "target_field": target_field, "source_field": source_field,
        "target_downsample": target_ds, "source_downsample": source_ds,
        "scale_prior": scale_prior, "scale_source": scale_source,
        "source_shape_yx": mov_full,
    }


# ─── Landmarks ───────────────────────────────────────────────────────────────

LANDMARK_MODELS = ("similarity", "affine")


def compute_landmark_affine(reference_pts_yx, moving_pts_yx, model="similarity"):
    """Fit the transform mapping *moving* landmarks onto *reference* landmarks.

    ``model`` is ``"similarity"`` (rotation, uniform scale, translation; needs 2+
    pairs, 3+ recommended) or ``"affine"`` (adds shear and anisotropic scale;
    needs 3+ pairs, and well-spread ones).

    Returns ``(affine_3x3_yx, residuals)`` with residuals in reference pixels.
    """
    from skimage.transform import AffineTransform, SimilarityTransform

    ref = np.asarray(reference_pts_yx, dtype=np.float64).reshape(-1, 2)
    mov = np.asarray(moving_pts_yx, dtype=np.float64).reshape(-1, 2)
    if len(ref) != len(mov):
        raise ValueError(f"landmark counts differ: {len(ref)} reference, {len(mov)} moving")
    if model not in LANDMARK_MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of {LANDMARK_MODELS}")
    need = 3 if model == "affine" else 2
    if len(ref) < need:
        raise ValueError(f"a {model} fit needs at least {need} landmark pairs")

    cls = SimilarityTransform if model == "similarity" else AffineTransform
    # skimage works in (x, y).
    tform = cls.from_estimate(mov[:, ::-1], ref[:, ::-1])
    if not tform:
        raise ValueError("the landmark fit failed — are the points collinear?")
    affine_3x3 = _P_SWAP @ np.asarray(tform.params, dtype=np.float64) @ _P_SWAP
    residuals = np.linalg.norm(apply_affine(affine_3x3, mov) - ref, axis=1)
    return affine_3x3, residuals
