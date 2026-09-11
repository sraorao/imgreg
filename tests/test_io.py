"""Reading TIFF / OME-TIFF / SVS-style / CZI images as lazy pyramids."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from imgreg.io import open_image
from imgreg.registration import BRIGHTFIELD, FLUORESCENCE


def _gray(shape=(1200, 900), seed=0, dtype=np.uint8):
    rng = np.random.default_rng(seed)
    return rng.integers(0, np.iinfo(dtype).max, shape, dtype=dtype)


def test_a_flat_tiff_gets_synthesised_levels(tmp_path):
    data = _gray()
    path = tmp_path / "flat.tif"
    tifffile.imwrite(path, data, resolution=(1e4 / 0.5, 1e4 / 0.5), resolutionunit="CENTIMETER")

    src = open_image(path)

    assert src.channel_axis is None and not src.rgb
    assert src.default_modality() == FLUORESCENCE
    assert src.pixel_size_um == pytest.approx(0.5)
    assert len(src.pyramid) >= 2
    assert src.pyramid[1].shape == (600, 450)
    assert np.array_equal(np.asarray(src.pyramid[0]), data)
    src.close()


def test_an_ome_tiff_pyramid_keeps_its_levels_names_and_pixel_size(tmp_path):
    levels = [np.stack([_gray((1024, 768), seed=i, dtype=np.uint16) for i in range(3)])]
    for _ in range(2):
        levels.append(levels[-1][:, ::2, ::2].copy())
    path = tmp_path / "multi.ome.tif"
    with tifffile.TiffWriter(path, ome=True) as tw:
        tw.write(levels[0], subifds=2, tile=(256, 256),
                 metadata={"axes": "CYX", "PhysicalSizeX": 0.325, "PhysicalSizeY": 0.325,
                           "Channel": {"Name": ["CD3", "DAPI", "PanCK"]}})
        for lv in levels[1:]:
            tw.write(lv, subfiletype=1, tile=(256, 256))

    src = open_image(path)

    assert len(src.pyramid) == 3
    assert src.channel_axis == 0
    assert src.channel_names == ["CD3", "DAPI", "PanCK"]
    assert src.default_nuclear_channel() == 1
    assert src.pixel_size_um == pytest.approx(0.325)
    assert src.shape_yx == (1024, 768)
    assert np.array_equal(np.asarray(src.pyramid[2]), levels[2])
    reg = src.reg_image()
    assert reg.channel == 1 and reg.modality == FLUORESCENCE
    src.close()


def test_an_rgb_tiff_is_brightfield(tmp_path):
    rgb = np.stack([_gray(seed=i) for i in range(3)], axis=-1)
    path = tmp_path / "he.tif"
    tifffile.imwrite(path, rgb, photometric="rgb")

    src = open_image(path)

    assert src.rgb and src.channel_axis == 2
    assert src.default_modality() == BRIGHTFIELD
    assert src.channel_names == ["R", "G", "B"]
    src.close()


def test_an_svs_style_mpp_description_is_read(tmp_path):
    path = tmp_path / "scan.tif"
    tifffile.imwrite(path, _gray(), description="Scanner|AppMag = 20|MPP = 0.4990|Date = x")
    src = open_image(path)
    assert src.pixel_size_um == pytest.approx(0.499)
    src.close()


def test_a_meaningless_72_dpi_default_is_not_taken_as_a_pixel_size(tmp_path):
    path = tmp_path / "dpi.tif"
    tifffile.imwrite(path, _gray(), resolution=(72, 72), resolutionunit="INCH")
    src = open_image(path)
    assert src.pixel_size_um is None
    src.close()


def test_extra_axes_are_reduced_to_their_first_index(tmp_path):
    stack = np.stack([_gray((300, 200), seed=i) for i in range(4)])
    path = tmp_path / "z.ome.tif"
    tifffile.imwrite(path, stack, ome=True, metadata={"axes": "ZYX"})

    src = open_image(path)

    assert src.shape_yx == (300, 200) and src.channel_axis is None
    assert np.array_equal(np.asarray(src.pyramid[0]), stack[0])
    assert any("Z" in n for n in src.notes)
    src.close()


# ── CZI, against real files when they are on this machine ────────────────────
# czifile cannot write CZI, so there is no synthetic fixture.

SMALL_IF_CZI = Path("/path/to/multichannel.czi")
SLIDE_CZI = Path("/path/to/whole_slide.czi")


@pytest.mark.skipif(not SMALL_IF_CZI.exists(), reason="local CZI sample not present")
def test_a_multichannel_czi_opens_with_names_and_pixel_size():
    src = open_image(SMALL_IF_CZI)
    assert src.channel_axis == 0 and src.n_channels == 3
    assert "DAPI" in src.channel_names[src.default_nuclear_channel()]
    assert src.pixel_size_um == pytest.approx(0.4143, rel=1e-3)
    assert src.shape_yx == (1024, 1024)
    src.close()


@pytest.mark.skipif(not SLIDE_CZI.exists(), reason="local whole-slide CZI not present")
def test_a_whole_slide_czi_is_a_lazy_pyramid_matching_direct_reads():
    import czifile

    src = open_image(SLIDE_CZI)
    assert src.rgb and len(src.pyramid) >= 5
    assert src.shape_yx == (171422, 243302)
    smallest = np.asarray(src.pyramid[-1])
    with czifile.CziFile(SLIDE_CZI) as czi:
        direct = czi.scenes[0].levels[-1].asarray()
    assert smallest.shape == direct.shape
    assert np.array_equal(smallest, direct)
    # A block from the middle of level 0 is a real read of the right shape.
    block = np.asarray(src.pyramid[0][80000:80300, 120000:120500])
    assert block.shape == (300, 500, 3) and block.any()
    src.close()
