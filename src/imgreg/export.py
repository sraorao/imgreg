"""Saving and loading: landmarks, affines, sessions, and registered images.

Every matrix is a 3x3 homogeneous affine in napari (y, x) order unless a key or
name says ``xy``. See README "Coordinate conventions".
"""

from __future__ import annotations

import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from imgreg.registration import flip_matrix, to_xy

SESSION_VERSION = 1


def _as_list(m):
    return None if m is None else np.asarray(m, dtype=np.float64).tolist()


def _as_array(v, shape=None):
    if v is None:
        return None
    a = np.asarray(v, dtype=np.float64)
    return a.reshape(shape) if shape is not None and a.size else a


def combined_affine(fit_yx, shape_yx, flip_v=False, flip_h=False) -> np.ndarray:
    """Raw moving pixels -> reference pixels: ``fit @ flip`` (identity fit if None)."""
    fit = np.eye(3) if fit_yx is None else np.asarray(fit_yx, dtype=np.float64)
    return fit @ flip_matrix(shape_yx, flip_v, flip_h)


# ─── Landmarks ───────────────────────────────────────────────────────────────

def save_landmarks(path, reference_yx, moving_yx, *, fit_affine_yx=None, flip_v=False,
                   flip_h=False, reference_file=None, moving_file=None, model=None):
    """Write landmark pairs (and the fit, if any) to JSON.

    ``moving_yx`` must be in the **flipped** moving frame, the frame the fit maps,
    so the file is self-consistent: ``fit_affine_yx @ moving ~= reference``.
    """
    data = {
        "reference_landmarks_yx": _as_list(np.asarray(reference_yx).reshape(-1, 2)),
        "moving_landmarks_yx": _as_list(np.asarray(moving_yx).reshape(-1, 2)),
        "flip_v": bool(flip_v),
        "flip_h": bool(flip_h),
    }
    if fit_affine_yx is not None:
        data["affine_3x3_yx"] = _as_list(fit_affine_yx)
    if model:
        data["model"] = model
    if reference_file:
        data["reference_file"] = str(reference_file)
    if moving_file:
        data["moving_file"] = str(moving_file)
    Path(path).write_text(json.dumps(data, indent=2))


def load_landmarks(path) -> dict:
    """Read a landmark JSON written by :func:`save_landmarks` or by PALMS.

    Returns ``reference_landmarks_yx`` / ``moving_landmarks_yx`` as (N, 2)
    arrays (moving in the flipped frame), ``flip_v`` / ``flip_h``, and
    optionally ``affine_3x3_yx``, ``model`` and the file names.
    """
    raw = json.loads(Path(path).read_text())
    ref = raw.get("reference_landmarks_yx", raw.get("xenium_landmarks_yx"))
    mov = raw.get("moving_landmarks_yx", raw.get("he_landmarks_yx"))
    if ref is None or mov is None:
        raise ValueError(f"{Path(path).name} does not contain landmark pairs")
    out = {
        "reference_landmarks_yx": _as_array(ref, (-1, 2)),
        "moving_landmarks_yx": _as_array(mov, (-1, 2)),
        "flip_v": bool(raw.get("flip_v", False)),
        "flip_h": bool(raw.get("flip_h", False)),
    }
    if raw.get("affine_3x3_yx") is not None:
        out["affine_3x3_yx"] = _as_array(raw["affine_3x3_yx"])
    for key in ("model", "reference_file", "moving_file"):
        if key in raw:
            out[key] = raw[key]
    if "he_filename" in raw and "moving_file" not in out:
        out["moving_file"] = raw["he_filename"]
    return out


# ─── Affines ─────────────────────────────────────────────────────────────────

def affine_record(fit_yx, moving_shape_yx, *, flip_v=False, flip_h=False,
                  reference_px_um=None, moving_px_um=None, reference_file=None,
                  moving_file=None, source=None) -> dict:
    """Everything needed to reuse a registration elsewhere, as a JSON-able dict."""
    combined = combined_affine(fit_yx, moving_shape_yx, flip_v, flip_h)
    rec = {
        "description": "combined_affine_yx maps raw full-resolution moving pixels "
                       "(y, x) to reference pixels (y, x); combined = fit @ flip",
        "combined_affine_yx": _as_list(combined),
        "combined_affine_xy": _as_list(to_xy(combined)),
        "fit_affine_yx": _as_list(np.eye(3) if fit_yx is None else fit_yx),
        "flip_v": bool(flip_v),
        "flip_h": bool(flip_h),
        "moving_shape_yx": [int(moving_shape_yx[0]), int(moving_shape_yx[1])],
        "reference_pixel_size_um": reference_px_um,
        "moving_pixel_size_um": moving_px_um,
    }
    if reference_px_um and moving_px_um:
        s_ref = np.diag([reference_px_um, reference_px_um, 1.0])
        s_mov_inv = np.diag([1.0 / moving_px_um, 1.0 / moving_px_um, 1.0])
        rec["combined_affine_um_yx"] = _as_list(s_ref @ combined @ s_mov_inv)
    if source:
        rec["source"] = source
    if reference_file:
        rec["reference_file"] = str(reference_file)
    if moving_file:
        rec["moving_file"] = str(moving_file)
    return rec


def save_affine(path_json, record: dict, write_csv: bool = True):
    """Write the affine record to JSON and, beside it, the (x, y) 3x3 CSV.

    Returns the CSV path (or None).
    """
    path_json = Path(path_json)
    path_json.write_text(json.dumps(record, indent=2))
    if not write_csv:
        return None
    stem = path_json.name[:-5] if path_json.name.endswith(".json") else path_json.name
    csv_path = path_json.with_name(stem + ".csv")
    np.savetxt(csv_path, np.asarray(record["combined_affine_xy"]), delimiter=",", fmt="%.10g")
    return csv_path


def load_affine(path) -> np.ndarray:
    """The combined (y, x) affine from an affine JSON, or from a 3x3 (x, y) CSV."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return to_xy(np.loadtxt(path, delimiter=",").reshape(3, 3))
    raw = json.loads(path.read_text())
    return _as_array(raw["combined_affine_yx"])


# ─── Session ─────────────────────────────────────────────────────────────────

def save_session(path, reference: int, images: list[dict], grid: dict | None = None):
    """Write a session. Each image dict holds its path and registration state.

    ``grid`` holds the grid / stain-intensity settings, if any.

    Paths are stored both absolute and relative to the session file, so a
    folder of images plus its session can be moved together.
    """
    path = Path(path).resolve()
    entries = []
    for img in images:
        e = {k: (_as_list(v) if isinstance(v, np.ndarray) else v) for k, v in img.items()}
        abs_path = Path(img["path"]).resolve()
        e["path"] = str(abs_path)
        try:
            e["relative_path"] = os.path.relpath(abs_path, path.parent)
        except ValueError:          # different drive on Windows
            e["relative_path"] = None
        entries.append(e)
    data = {"imgreg_session": SESSION_VERSION, "reference": int(reference), "images": entries}
    if grid is not None:
        data["grid"] = grid
    path.write_text(json.dumps(data, indent=2))


def load_session(path) -> dict:
    """Read a session; each image's ``path`` is resolved (relative path first)."""
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if "imgreg_session" not in data:
        raise ValueError(f"{path.name} is not an imgreg session file")
    for e in data["images"]:
        rel = e.get("relative_path")
        if rel and (path.parent / rel).exists():
            e["path"] = str((path.parent / rel).resolve())
        for key in ("coarse", "fine"):
            if e.get(key) is not None:
                e[key] = _as_array(e[key])
        for key in ("reference_landmarks_yx", "moving_landmarks_yx"):
            e[key] = _as_array(e.get(key) or [], (-1, 2)) if e.get(key) else np.empty((0, 2))
    return data


# ─── Registered-image export ─────────────────────────────────────────────────

_TILE = 512
_MIN_EXPORT_LEVEL_SIDE = 512


def _warp_block(block, m_xy, out_hw, channel_axis):
    """Warp a (Y, X[, C]) or (C, Y, X) block with an inverse map (dst -> src)."""
    import cv2

    dtype = block.dtype
    work = block if dtype in (np.uint8, np.uint16, np.int16, np.float32, np.float64) \
        else block.astype(np.float32)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    h, w = out_hw
    if channel_axis is None:
        out = cv2.warpAffine(np.ascontiguousarray(work), m_xy, (w, h), flags=flags,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    elif channel_axis == work.ndim - 1 and work.shape[-1] <= 4:
        out = cv2.warpAffine(np.ascontiguousarray(work), m_xy, (w, h), flags=flags,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if out.ndim == 2:
            out = out[..., None]
    else:
        planes = np.moveaxis(work, channel_axis, 0)
        out = np.stack([cv2.warpAffine(np.ascontiguousarray(p), m_xy, (w, h), flags=flags,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                        for p in planes], axis=channel_axis)
    return out.astype(dtype, copy=False)


def _level_downsample(src, level):
    base_h, base_w = src.shape_yx
    shape = list(level.shape)
    if src.channel_axis is not None:
        del shape[src.channel_axis]
    return base_h / shape[0], base_w / shape[1]


def _render_tile(src, combined_yx, out_scale, oy0, ox0, th, tw, plane=None):
    """One output tile of the moving image resampled into the reference frame.

    Output-level pixel ``o`` is reference pixel ``o * out_scale``; that is raw
    moving pixel ``inv(combined) @ (o * out_scale)``; read from the coarsest
    source level that is still at least as fine as the output needs.

    For a channel-first image, ``plane`` renders just that channel as (th, tw).
    """
    inv = np.linalg.inv(combined_yx)
    # Moving pixels per output pixel, to pick the source level.
    moving_per_out = out_scale * np.sqrt(abs(np.linalg.det(inv[:2, :2])))
    best = 0
    for i, level in enumerate(src.pyramid):
        dy, dx = _level_downsample(src, level)
        if max(dy, dx) <= moving_per_out * 1.01:
            best = i
    level = src.pyramid[best]
    dy, dx = _level_downsample(src, level)
    to_level = np.diag([1.0 / dy, 1.0 / dx, 1.0]) @ inv @ np.diag([out_scale, out_scale, 1.0])

    corners = np.array([[oy0, ox0], [oy0, ox0 + tw], [oy0 + th, ox0], [oy0 + th, ox0 + tw]],
                       dtype=np.float64)
    mapped = (to_level @ np.hstack([corners, np.ones((4, 1))]).T).T[:, :2]
    lh, lw = (level.shape[:2] if src.channel_axis in (None, 2)
              else level.shape[1:3])
    sy0 = int(np.floor(mapped[:, 0].min())) - 2
    sx0 = int(np.floor(mapped[:, 1].min())) - 2
    sy1 = int(np.ceil(mapped[:, 0].max())) + 3
    sx1 = int(np.ceil(mapped[:, 1].max())) + 3
    cy0, cx0, cy1, cx1 = max(sy0, 0), max(sx0, 0), min(sy1, lh), min(sx1, lw)

    ca = src.channel_axis
    if ca == 0 and plane is not None:
        out_shape, warp_axis = (th, tw), None
    elif ca is None:
        out_shape, warp_axis = (th, tw), None
    elif ca == 0:
        out_shape, warp_axis = (level.shape[0], th, tw), 0
    else:
        out_shape, warp_axis = (th, tw, level.shape[-1]), ca
    if cy0 >= cy1 or cx0 >= cx1:
        return np.zeros(out_shape, dtype=level.dtype)
    if ca == 0:
        block = np.asarray(level[plane if plane is not None else slice(None),
                                 cy0:cy1, cx0:cx1])
    else:
        block = np.asarray(level[cy0:cy1, cx0:cx1])
    # Output tile pixel t -> level pixel, relative to the block's origin.
    tile_map = (np.array([[1, 0, -cy0], [0, 1, -cx0], [0, 0, 1]], dtype=np.float64)
                @ to_level @ np.array([[1, 0, oy0], [0, 1, ox0], [0, 0, 1]], dtype=np.float64))
    out = _warp_block(block, to_xy(tile_map)[:2], (th, tw), warp_axis)
    return out.reshape(out_shape)


def export_levels(reference_shape_yx) -> list[tuple[int, int, int]]:
    """``(scale, height, width)`` of every level the exported pyramid will have."""
    h, w = reference_shape_yx
    levels = [(1, int(h), int(w))]
    scale = 1
    while max(h, w) / (scale * 2) >= _MIN_EXPORT_LEVEL_SIDE:
        scale *= 2
        levels.append((scale, -(-int(h) // scale), -(-int(w) // scale)))
    return levels


def export_registered(path, src, combined_yx, reference_shape_yx, reference_px_um=None,
                      compression="zlib", progress=None, workers=4):
    """Write *src* resampled into the reference frame as a tiled, pyramidal OME-TIFF.

    Tiles are rendered independently (each maps back through the inverse affine
    to a source block, read from the nearest source pyramid level) and streamed
    to disk, so memory stays bounded whatever the slide size. ``progress`` is
    called as ``progress(done_tiles, total_tiles)``.
    """
    import tifffile

    combined_yx = np.asarray(combined_yx, dtype=np.float64)
    levels = export_levels(reference_shape_yx)
    ca = src.channel_axis
    base = src.pyramid[0]
    n_planes = base.shape[0] if ca == 0 else 1

    def tiles_per_level(h, w):
        return -(-h // _TILE) * -(-w // _TILE)

    total = sum(tiles_per_level(h, w) * n_planes for _, h, w in levels)
    done = [0]

    def generate(scale, h, w):
        """Tiles in TIFF order: per plane, row-major; each padded to _TILE.

        Channel-first images are rendered one plane at a time (tifffile wants
        every tile of plane 0, then plane 1, ...), so memory stays bounded by
        the prefetch window whatever the slide size or channel count.
        """
        coords = [(oy, ox) for oy in range(0, h, _TILE) for ox in range(0, w, _TILE)]
        planes = list(range(n_planes)) if ca == 0 else [None]

        def render(c, p):
            oy, ox = c
            th, tw = min(_TILE, h - oy), min(_TILE, w - ox)
            tile = _render_tile(src, combined_yx, scale, oy, ox, th, tw, plane=p)
            if (th, tw) != (_TILE, _TILE):
                pad = [(0, 0)] * tile.ndim
                pad[0] = (0, _TILE - th)
                pad[1] = (0, _TILE - tw)
                tile = np.pad(tile, pad)
            return tile

        # Render ahead on a thread pool but yield strictly in order, with a
        # bounded window so memory does not grow with the slide.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            window = deque()
            for p in planes:
                for c in coords:
                    window.append(pool.submit(render, c, p))
                    if len(window) > 4 * workers:
                        yield window.popleft().result()
                        done[0] += 1
                        if progress is not None:
                            progress(done[0], total)
            while window:
                yield window.popleft().result()
                done[0] += 1
                if progress is not None:
                    progress(done[0], total)

    if ca is None:
        axes, photometric = "YX", "minisblack"
        shape_of = lambda h, w: (h, w)  # noqa: E731
    elif ca == 0:
        axes, photometric = "CYX", "minisblack"
        shape_of = lambda h, w: (n_planes, h, w)  # noqa: E731
    else:
        axes = "YXS"
        photometric = "rgb" if base.shape[-1] in (3, 4) else "minisblack"
        shape_of = lambda h, w: (h, w, base.shape[-1])  # noqa: E731

    metadata = {"axes": axes}
    if ca == 0:
        metadata["Channel"] = {"Name": list(src.channel_names)}
    resolution_kw = {}
    if reference_px_um:
        metadata.update(PhysicalSizeX=reference_px_um, PhysicalSizeXUnit="µm",
                        PhysicalSizeY=reference_px_um, PhysicalSizeYUnit="µm")
        resolution_kw = dict(resolution=(1e4 / reference_px_um, 1e4 / reference_px_um),
                             resolutionunit="CENTIMETER")

    common = dict(dtype=base.dtype, tile=(_TILE, _TILE), photometric=photometric,
                  compression=compression)
    with tifffile.TiffWriter(path, bigtiff=True, ome=True) as tw:
        scale, h, w = levels[0]
        tw.write(generate(scale, h, w), shape=shape_of(h, w), subifds=len(levels) - 1,
                 metadata=metadata, **resolution_kw, **common)
        for scale, h, w in levels[1:]:
            kw = {}
            if reference_px_um:
                px = reference_px_um * scale
                kw = dict(resolution=(1e4 / px, 1e4 / px), resolutionunit="CENTIMETER")
            tw.write(generate(scale, h, w), shape=shape_of(h, w), subfiletype=1, **kw,
                     **common)
    return path
