"""Open TIFF / OME-TIFF / SVS (via tifffile) and CZI (via czifile) as lazy pyramids.

Every image comes back as an :class:`ImageSource`: a list of dask arrays, finest
first, laid out as (Y, X), (Y, X, C) or (C, Y, X), plus the metadata the
registration needs (pixel size, channel names, whether it is RGB). Nothing is
read until napari draws a tile or a fit asks for a level.

Axes other than Y, X and the channel (Z, T, ...) are reduced to their first
index. Files without a stored pyramid get one synthesised lazily by 2x mean
pooling, so a large flat TIFF still browses smoothly.
"""

from __future__ import annotations

import re
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import dask.array as da
import numpy as np

from imgreg.registration import BRIGHTFIELD, FLUORESCENCE, RegImage

#: File extensions offered in the open dialog. tifffile also reads NDPI, SCN,
#: QPTIFF and BigTIFF, so they come for free.
SUFFIXES = (".tif", ".tiff", ".ome.tif", ".ome.tiff", ".svs", ".czi", ".ndpi", ".scn",
            ".qptiff", ".btf")
FILE_FILTER = ("Images (" + " ".join(f"*{s}" for s in SUFFIXES) + ");;All files (*)")

#: Synthesised levels stop once the longest side drops below this.
_MIN_LEVEL_SIDE = 256
_MAX_SYNTHETIC_LEVELS = 8
#: Chunk size (level pixels) for lazily read CZI levels.
_CZI_CHUNK = 2048
#: CZI images smaller than this many pixels are read whole into memory.
_CZI_IN_MEMORY_PIXELS = 64 * 1024 * 1024

_NUCLEAR_NAME = re.compile(r"dapi|hoechst|nuclei|nuclear|draq5|sytox|\bdna\b", re.I)


@dataclass
class ImageSource:
    """One opened image: a lazy pyramid plus the metadata registration needs."""

    path: str
    pyramid: list
    channel_axis: int | None
    channel_names: list[str]
    rgb: bool
    pixel_size_um: float | None
    scene: int = 0
    scene_names: list[str] = field(default_factory=lambda: ["0"])
    notes: list[str] = field(default_factory=list)
    handle: object = None

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def shape_yx(self) -> tuple[int, int]:
        shape = list(self.pyramid[0].shape)
        if self.channel_axis is not None:
            del shape[self.channel_axis]
        return int(shape[0]), int(shape[1])

    @property
    def n_channels(self) -> int:
        return 1 if self.channel_axis is None else int(self.pyramid[0].shape[self.channel_axis])

    @property
    def dtype(self):
        return self.pyramid[0].dtype

    def default_modality(self) -> str:
        return BRIGHTFIELD if self.rgb else FLUORESCENCE

    def default_nuclear_channel(self) -> int:
        """The first channel whose name says it is a nuclear stain, else 0."""
        for i, name in enumerate(self.channel_names):
            if _NUCLEAR_NAME.search(name or ""):
                return i
        return 0

    def reg_image(self, modality=None, channel=None, pixel_size_um=None) -> RegImage:
        return RegImage(
            pyramid=self.pyramid,
            modality=modality or self.default_modality(),
            channel_axis=self.channel_axis,
            channel=self.default_nuclear_channel() if channel is None else int(channel),
            pixel_size_um=pixel_size_um if pixel_size_um else self.pixel_size_um,
        )

    def describe(self) -> str:
        base = self.pyramid[0]
        px = f"{self.pixel_size_um:.4g} um/px" if self.pixel_size_um else "pixel size unknown"
        kind = "RGB" if self.rgb else f"{self.n_channels} channel(s)"
        return (f"{self.name}: {self.shape_yx[1]}x{self.shape_yx[0]} px, {kind}, "
                f"{base.dtype}, {len(self.pyramid)} level(s), {px}")

    def close(self):
        handle, self.handle = self.handle, None
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass


def open_image(path, scene: int = 0) -> ImageSource:
    """Open *path* lazily. ``scene`` selects a CZI scene or a TIFF series."""
    path = str(path)
    if path.lower().endswith(".czi"):
        return _open_czi(path, scene)
    return _open_tiff(path, scene)


# ─── Shared helpers ──────────────────────────────────────────────────────────

def _layout(axes: str, shape) -> tuple[tuple, int | None, list[str]]:
    """How to reduce an axes string to (Y, X[, C]).

    Returns ``(selection, channel_axis, kept_axes)``: an index tuple taking the
    first element of every extra axis, the channel axis position after that
    selection, and the axes that remain.
    """
    axes = axes.upper()
    channel = "S" if "S" in axes and shape[axes.index("S")] in (3, 4) else (
        "C" if "C" in axes else ("S" if "S" in axes else None))
    selection, kept = [], []
    for ax, n in zip(axes, shape):
        if ax in ("Y", "X") or ax == channel:
            selection.append(slice(None))
            kept.append(ax)
        else:
            selection.append(0)
    channel_axis = kept.index(channel) if channel in kept else None
    return tuple(selection), channel_axis, kept


def _guess_channel_axis(shape) -> int | None:
    if len(shape) < 3:
        return None
    return len(shape) - 1 if shape[-1] in (3, 4) else 0


def _validate_pyramid(pyramid, channel_axis, notes) -> list:
    """Return *pyramid* unchanged, or ``[pyramid[0]]`` if any sub-level fails to decode.

    Probing the first small patch of each native sub-level catches corrupt tiles
    (e.g. a JPEG tile whose data starts with 0x00 bytes) that would otherwise be
    silently warped into the registered output with wrong pixel values.
    """
    for lv in pyramid[1:]:
        try:
            lslice = tuple(slice(0, min(s, 64)) for s in lv.shape)
            np.asarray(lv[lslice])
        except Exception:
            notes.append("native sub-levels discarded (decode error); "
                         "synthesising from base")
            return [pyramid[0]]
    return pyramid


def _synthesise_levels(base, channel_axis) -> list:
    """Lazy 2x mean-pooled levels below *base* until the long side is small."""
    pyramid = [base]
    current = base
    for _ in range(_MAX_SYNTHETIC_LEVELS):
        spatial = [ax for ax in range(current.ndim) if ax != channel_axis]
        if max(current.shape[ax] for ax in spatial) // 2 < _MIN_LEVEL_SIDE:
            break
        trimmed = current[tuple(
            slice(0, current.shape[ax] - current.shape[ax] % 2) if ax in spatial else slice(None)
            for ax in range(current.ndim))]
        current = da.coarsen(np.mean, trimmed, {ax: 2 for ax in spatial},
                             trim_excess=True).astype(base.dtype)
        pyramid.append(current)
    return pyramid


def _finish(path, pyramid, channel_axis, names, pixel_size_um, scene, scene_names, handle,
            notes) -> ImageSource:
    base = pyramid[0]
    n_ch = 1 if channel_axis is None else base.shape[channel_axis]
    if channel_axis is not None and n_ch == 1:
        pyramid = [level[(slice(None),) * channel_axis + (0,)] for level in pyramid]
        channel_axis = None
        n_ch = 1
    rgb = bool(channel_axis is not None and channel_axis == base.ndim - 1
               and n_ch in (3, 4) and base.dtype == np.uint8)
    if rgb:
        names = ["R", "G", "B", "A"][:n_ch]
    elif not names or len(names) != n_ch:
        names = [f"C{i}" for i in range(n_ch)]
    if len(pyramid) == 1:
        pyramid = _synthesise_levels(pyramid[0], channel_axis)
    return ImageSource(path=path, pyramid=pyramid, channel_axis=channel_axis,
                       channel_names=list(names), rgb=rgb, pixel_size_um=pixel_size_um,
                       scene=scene, scene_names=scene_names, notes=notes, handle=handle)


# ─── TIFF family ─────────────────────────────────────────────────────────────

_TO_UM = {"µm": 1.0, "um": 1.0, "μm": 1.0, "micron": 1.0, "microns": 1.0,
          "nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6}


def _ome_root(tif):
    ome = getattr(tif, "ome_metadata", None)
    if not ome:
        return None, ""
    try:
        root = ET.fromstring(ome)
    except ET.ParseError:
        return None, ""
    ns = re.match(r"\{.*\}", root.tag)
    return root, (ns.group(0) if ns else "")


def tiff_pixel_size_um(tif, series: int = 0) -> float | None:
    """Pixel size in microns from OME-XML, an SVS ``MPP =`` tag, or TIFF resolution.

    Never raises; a file with no usable metadata is the ordinary case. TIFF
    resolution tags are only trusted in cm/inch units and within a plausible
    microscopy range, because many writers store a meaningless 72 dpi default.
    """
    root, ns = _ome_root(tif)
    if root is not None:
        images = root.findall(f"{ns}Image")
        image = images[series] if series < len(images) else (images[0] if images else None)
        pixels = image.find(f"{ns}Pixels") if image is not None else None
        if pixels is not None and pixels.get("PhysicalSizeX"):
            try:
                value = float(pixels.get("PhysicalSizeX"))
                factor = _TO_UM.get(pixels.get("PhysicalSizeXUnit", "µm"))
                if factor and value > 0:
                    return value * factor
            except ValueError:
                pass
    try:
        desc = tif.pages.first.description or ""
        m = re.search(r"\bMPP\s*=\s*([0-9.]+)", desc)
        if m and float(m.group(1)) > 0:
            return float(m.group(1))
    except Exception:
        pass
    try:
        tags = tif.pages.first.tags
        xres = tags["XResolution"].value
        unit = int(tags["ResolutionUnit"].value)
        per_unit = xres[0] / xres[1] if isinstance(xres, tuple) else float(xres)
        if per_unit > 0 and unit in (2, 3):
            um = (25400.0 if unit == 2 else 10000.0) / per_unit
            if 0.01 <= um <= 100.0:
                return um
    except Exception:
        pass
    return None


def _ome_channel_names(tif, series: int) -> list[str]:
    root, ns = _ome_root(tif)
    if root is None:
        return []
    images = root.findall(f"{ns}Image")
    if not images:
        return []
    pixels = images[min(series, len(images) - 1)].find(f"{ns}Pixels")
    if pixels is None:
        return []
    return [ch.get("Name") or ch.get("Fluor") or ch.get("ID") or ""
            for ch in pixels.findall(f"{ns}Channel")]


def _zarr_level(tif, series, level):
    import zarr

    store = tif.aszarr(series=series, level=level)
    z = zarr.open(store, mode="r")
    return da.from_array(z, chunks=getattr(z, "chunks", None) or "auto")


def _open_tiff(path, scene=0) -> ImageSource:
    import tifffile

    tif = tifffile.TiffFile(path)
    try:
        scene_names = [s.name or f"series {i}" for i, s in enumerate(tif.series)]
        scene = int(min(max(scene, 0), len(tif.series) - 1))
        series = tif.series[scene]
        axes = series.axes or ""
        levels = [_zarr_level(tif, scene, i) for i in range(len(series.levels))]
        notes = []
        if axes and len(axes) == levels[0].ndim:
            selection, channel_axis, kept = _layout(axes, levels[0].shape)
            dropped = [a for a in axes.upper() if a not in kept]
            if dropped:
                notes.append(f"axes {''.join(dropped)} reduced to their first index")
            pyramid = [lv[selection] for lv in levels]
        else:
            pyramid = levels
            channel_axis = _guess_channel_axis(levels[0].shape)
        if len(pyramid) > 1:
            pyramid = _validate_pyramid(pyramid, channel_axis, notes)
        names = _ome_channel_names(tif, scene)
        return _finish(path, pyramid, channel_axis, names, tiff_pixel_size_um(tif, scene),
                       scene, scene_names, tif, notes)
    except Exception:
        tif.close()
        raise


# ─── CZI ─────────────────────────────────────────────────────────────────────

def _czi_channel_names(img, n) -> list[str]:
    try:
        channels = img.channels
        names = list(channels.keys()) if isinstance(channels, dict) else []
        # Prefer the stain name when it says more (e.g. "DAPI" for "DAPI-T4").
        out = []
        for key in names:
            info = channels[key] if isinstance(channels, dict) else {}
            fluor = (info or {}).get("Fluor") or (info or {}).get("DyeName")
            out.append(f"{key} ({fluor})" if fluor and fluor not in key else key)
        return out if len(out) == n else []
    except Exception:
        return []


def _czi_level_dask(level, base_sizes, dims, selection, lock):
    """A dask array over one CZI pyramid level, read by level-0 ROIs.

    czifile addresses ROIs in level-0 absolute coordinates and returns them at
    the level's resolution. A level's pixel grid starts at *its own* bbox origin
    (in level pixels) times the pyramid's nominal factor (2, 4, ... 256), not at
    the level-0 origin divided by the measured size ratio (255.57 on a real
    slide): using the latter shifted every level by one pixel.
    """
    sizes = level.sizes
    shape = tuple(sizes[d] for d in dims)
    fy = max(1, int(round(base_sizes["Y"] / sizes["Y"])))
    fx = max(1, int(round(base_sizes["X"] / sizes["X"])))
    bx, by = level.bbox[0], level.bbox[1]
    yi, xi = dims.index("Y"), dims.index("X")
    chunks = tuple(
        _CZI_CHUNK if d in ("Y", "X") else n for d, n in zip(dims, shape))

    def read(block_info=None):
        loc = block_info[None]["array-location"]
        (y0, y1), (x0, x1) = loc[yi], loc[xi]
        roi = ((bx + x0) * fx, (by + y0) * fy, (x1 - x0) * fx, (y1 - y0) * fy)
        want = tuple(b - a for a, b in loc)
        with lock:
            view = level(roi=roi, **selection)
        arr = view.asarray(fillvalue=0)
        # ROI rounding can differ from the block by a pixel; crop / pad to fit.
        out = np.zeros(want, dtype=level.dtype)
        region = tuple(slice(0, min(a, b)) for a, b in zip(arr.shape, want))
        out[region] = arr[region]
        return out

    return da.map_blocks(read, chunks=da.core.normalize_chunks(chunks, shape),
                         dtype=level.dtype, meta=np.empty((0,) * len(shape), level.dtype))


def _open_czi(path, scene=0) -> ImageSource:
    import czifile

    # memmap: lock-free parallel sub-block reads, which is what napari's tile
    # loading and dask's threaded scheduler do.
    czi = czifile.CziFile(path, memmap=True)
    try:
        keys = list(czi.scenes.keys())
        if not keys:
            raise ValueError(f"{Path(path).name}: no image scenes found")
        scene = int(min(max(scene, 0), len(keys) - 1))
        img = czi.scenes[keys[scene]]
        dims = list(img.dims)
        # One index of every axis other than Y, X and the channel (C or S).
        channel = "S" if "S" in dims else ("C" if "C" in dims else None)
        selection = {d: 0 for d in dims if d not in ("Y", "X", channel)}
        kept = [d for d in dims if d not in selection]
        notes = [f"axes {''.join(selection)} reduced to their first index"] if selection else []
        if selection:
            img = img(**selection)
        channel_axis = kept.index(channel) if channel else None

        levels = list(img.levels) if img.is_pyramid else [img]
        base = levels[0]
        n_pixels = base.sizes["Y"] * base.sizes["X"]
        lock = threading.Lock()
        if len(levels) == 1 and n_pixels <= _CZI_IN_MEMORY_PIXELS:
            pyramid = [da.from_array(np.asarray(base.asarray(fillvalue=0)),
                                     chunks=tuple(_CZI_CHUNK if d in ("Y", "X") else -1
                                                  for d in kept))]
        else:
            pyramid = [_czi_level_dask(lv, base.sizes, kept, {}, lock) for lv in levels]
        mpp = getattr(img, "mpp", None)
        px = float(np.mean(mpp)) if mpp and all(v and v > 0 for v in mpp) else None
        n_ch = 1 if channel_axis is None else pyramid[0].shape[channel_axis]
        names = _czi_channel_names(img, n_ch) if channel == "C" else []
        return _finish(path, pyramid, channel_axis, names, px, scene,
                       [str(k) for k in keys], czi, notes)
    except Exception:
        czi.close()
        raise
