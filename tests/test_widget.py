"""The dock widget end to end, in a real (hidden) napari viewer.

Needs a display (X11/Wayland); skipped otherwise. File dialogs and message boxes
are patched out, so the workflow runs unattended: load, coarse align, landmarks,
fine align, drag-to-adjust, affine / session / image export and restore.
"""

from __future__ import annotations

import csv
import os
import time

import numpy as np
import pytest
import tifffile

pytestmark = pytest.mark.skipif(
    not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
    reason="needs a display")

napari = pytest.importorskip("napari")

from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

from imgreg.registration import apply_affine, disagreement_px, flip_matrix  # noqa: E402
from imgreg.widget import RegistrationWidget  # noqa: E402

from test_nuclei import _dapi, _he, _scattered, _similarity_yx  # noqa: E402
from test_registration import _blobs, _brightfield, _target_from, to_xy  # noqa: E402


def _wait(cond, timeout=180.0):
    app = QApplication.instance()
    start = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.02)
        if time.time() - start > timeout:
            raise TimeoutError("condition not met in time")
    app.processEvents()


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


@pytest.fixture
def widget(viewer, monkeypatch):
    w = RegistrationWidget(viewer)
    viewer.window.add_dock_widget(w, name="Registration")
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    return w


def _save_to(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(path), "")))


def _open_from(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(path), "")))


def _density_pair(tmp_path):
    """Fluorescence OME-TIFF reference and brightfield TIFF moving image."""
    density = _blobs(shape=(400, 360), n=120, seed=11)
    ref_plane, truth_xy = _target_from(density, 1.25, 30.0, (520, 520))
    dapi = (ref_plane * 4000 + 100).astype(np.uint16)
    ref_path = tmp_path / "ref.ome.tif"
    tifffile.imwrite(ref_path, np.stack([np.full_like(dapi, 50), dapi]), ome=True,
                     metadata={"axes": "CYX", "PhysicalSizeX": 0.4, "PhysicalSizeY": 0.4,
                               "Channel": {"Name": ["CD3", "DAPI"]}})
    mov_path = tmp_path / "moving.tif"
    tifffile.imwrite(mov_path, _brightfield(density), photometric="rgb",
                     resolution=(1e4 / 0.5, 1e4 / 0.5), resolutionunit="CENTIMETER")
    return ref_path, mov_path, to_xy(truth_xy)


def test_load_coarse_landmarks_and_files(widget, tmp_path, monkeypatch):
    ref_path, mov_path, truth = _density_pair(tmp_path)
    widget.add_images([ref_path, mov_path])
    _wait(lambda: len(widget.entries) == 2 and not widget._busy)

    ref, mov = widget.entries
    assert widget.reference is ref
    assert ref.channel == 1 and ref.px_um == pytest.approx(0.4)
    assert mov.modality == "brightfield" and mov.px_um == pytest.approx(0.5)
    assert len(ref.layers) == 2 and len(mov.layers) == 1

    # Coarse align the moving image.
    # Not registered yet: listed under Measure, but greyed out.
    top = widget.measure_tree.topLevelItem(1)
    assert top.text(0).endswith("(not registered)") and not top.flags() & Qt.ItemFlag.ItemIsEnabled
    widget.image_list.setCurrentRow(1)
    assert widget.coarse_btn.isEnabled() and not widget.fine_btn.isEnabled()
    widget._on_coarse()
    _wait(lambda: not widget._busy)
    assert mov.coarse is not None, widget.status_label.text()
    assert disagreement_px(mov.coarse, truth, mov.src.shape_yx) < 3.0
    assert np.allclose(np.asarray(mov.layers[0].affine.affine_matrix), mov.world_affine())
    assert widget.fine_btn.isEnabled()

    # Landmarks, clicked on a horizontally flipped moving image.
    widget.flip_h.setChecked(True)
    assert mov.fit() is None                        # the flip cleared the fit
    flip = flip_matrix(mov.src.shape_yx, False, True)
    clicked = np.array([[40.0, 50.0], [350.0, 70.0], [200.0, 300.0], [90.0, 260.0]])
    mov.ref_lm.data = apply_affine(truth @ flip, clicked)
    mov.mov_lm.data = clicked
    assert list(mov.mov_lm.features["n"]) == [1, 2, 3, 4]
    assert widget.register_btn.isEnabled()
    widget._on_register()
    assert mov.fine_source == "landmarks"
    assert np.allclose(mov.fine, truth, atol=1e-6)

    # Affine files.
    _save_to(monkeypatch, tmp_path / "reg_affine.json")
    widget._on_save_affine()
    assert (tmp_path / "reg_affine.json").exists() and (tmp_path / "reg_affine.csv").exists()

    # Landmarks round trip through the file.
    _save_to(monkeypatch, tmp_path / "lm.json")
    widget._on_save_landmarks()
    widget._on_clear_landmarks()
    assert widget._pairs(mov) == 0 and mov.fine is None
    _open_from(monkeypatch, tmp_path / "lm.json")
    widget._on_load_landmarks()
    assert widget._pairs(mov) == 4 and mov.flip_h
    assert np.allclose(mov.mov_lm.data, clicked)
    assert np.allclose(mov.fine, truth, atol=1e-6)

    # Export into the reference frame.
    _save_to(monkeypatch, tmp_path / "moving_registered.ome.tif")
    widget._on_export()
    _wait(lambda: not widget._busy)
    with tifffile.TiffFile(tmp_path / "moving_registered.ome.tif") as tif:
        assert tif.series[0].shape == ref.src.shape_yx + (3,)

    # Grid over the tissue, per-tile stain means, CSV.
    widget.tile_spin.setValue(40.0)                 # 100 reference px at 0.4 um/px
    widget._on_create_grid()
    _wait(lambda: not widget._busy)
    grid = widget.grid
    assert grid is not None, widget.status_label.text()
    assert (grid.n_rows, grid.n_cols) == (6, 6) and 0 < grid.n_kept <= 36
    assert {"Grid", "Grid tiles", "Grid IDs"} <= {layer.name for layer in widget.viewer.layers}

    # One list of images, each with its stains; nothing is ticked to start with.
    tree = widget.measure_tree
    assert tree.topLevelItemCount() == 2
    top_ref, top_mov = tree.topLevelItem(0), tree.topLevelItem(1)
    assert top_ref.text(0) == f"★ {ref.name}" and top_mov.text(0) == mov.name
    assert top_ref.checkState(0) == Qt.CheckState.Unchecked and not mov.chosen_stains()
    widget._on_measure()
    assert not widget._heatmaps and "Nothing to measure" in widget.status_label.text()
    # Ticking an image ticks its usual stains; stains can also be ticked one by one.
    top_mov.setCheckState(0, Qt.CheckState.Checked)
    assert mov.stains == ["Haematoxylin", "Eosin"]
    assert top_mov.checkState(0) == Qt.CheckState.PartiallyChecked
    assert [top_ref.child(i).text(0) for i in range(2)] == ["CD3", "DAPI"]
    top_ref.child(1).setCheckState(0, Qt.CheckState.Checked)
    assert ref.stains == ["DAPI"] and top_ref.checkState(0) == Qt.CheckState.PartiallyChecked

    # Measure: one heat-map layer per image and stain, the first one shown.
    widget._on_measure()
    _wait(lambda: not widget._busy)
    keys = [(ref.name, "DAPI"), (mov.name, "Haematoxylin"), (mov.name, "Eosin")]
    assert list(widget._heatmaps) == keys, widget.status_label.text()
    heat = {k: hm.layer for k, hm in widget._heatmaps.items()}
    names = [layer.name for layer in widget.viewer.layers]
    for (name, stain), layer in heat.items():
        assert layer.name == f"Heat map: {name} — {stain}" and layer in widget.viewer.layers
        assert layer.data.shape == (6, 6, 4)
        assert np.all(layer.data[~grid.keep][:, 3] == 0)     # tiles without tissue: clear
        assert names.index(layer.name) < names.index("Grid")  # under the grid lines
    assert [layer.visible for layer in heat.values()] == [True, False, False]
    assert not widget._grid_layers[0].visible
    assert widget.heat_title.text() == f"Heat map: {ref.name} — DAPI"

    # Export CSV writes every heat map.
    _save_to(monkeypatch, tmp_path / "grid.csv")
    widget._on_export_csv()
    with open(tmp_path / "grid.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {(r["image"], r["stain"]) for r in rows} == set(keys)
    assert len(rows) == 3 * grid.n_kept
    assert any(r["mean_intensity"] for r in rows if r["image"] == mov.name)

    # Selecting a heat-map layer shows its scale and puts its values on the tile labels.
    widget.viewer.layers.selection.active = heat[(mov.name, "Eosin")]
    assert widget.heat_title.text() == f"Heat map: {mov.name} — Eosin"
    assert widget.heat_range_label.text().endswith("OD")
    by_tile = {r["tile_id"]: r["mean_intensity"] for r in rows
               if r["image"] == mov.name and r["stain"] == "Eosin"}
    ids = next(layer for layer in widget.viewer.layers if layer.name == "Grid IDs")
    for tile, value in zip(ids.features["tile"], ids.features["value"]):
        assert (by_tile[tile] == "" and np.isnan(value)) or \
            float(by_tile[tile]) == pytest.approx(value, rel=1e-5)

    # Measuring an image and stain again replaces its layer; the others stay.
    top_ref.setCheckState(0, Qt.CheckState.Unchecked)
    top_mov.child(1).setCheckState(0, Qt.CheckState.Unchecked)
    assert ref.stains == [] and mov.stains == ["Haematoxylin"]
    widget._on_measure()
    _wait(lambda: not widget._busy)
    assert list(widget._heatmaps) == [keys[0], keys[2], keys[1]]
    assert heat[keys[1]] not in widget.viewer.layers
    assert sum(layer.name.startswith("Heat map:") for layer in widget.viewer.layers) == 3
    # Deleting heat-map layers drops them from the export; the grid tint returns.
    for key in list(widget._heatmaps):
        widget.viewer.layers.remove(widget._heatmaps[key].layer)
    assert not widget._heatmaps and not widget.export_csv_btn.isEnabled()
    assert widget._grid_layers[0].visible and widget.heat_title.text() == ""

    # Session round trip.
    _save_to(monkeypatch, tmp_path / "session.json")
    widget._on_save_session()
    widget.load_session_file(tmp_path / "session.json")
    _wait(lambda: len(widget.entries) == 2 and not widget._busy and widget.grid is not None)
    assert widget.entries[0].stains == [] and widget.tile_spin.value() == 40.0
    assert widget.entries[1].stains == ["Haematoxylin"]
    assert widget.measure_tree.topLevelItem(1).checkState(0) == Qt.CheckState.PartiallyChecked
    assert widget.grid.n_kept == grid.n_kept
    back = widget.entries[1]
    # The affine came back in through Load Landmarks, so that is its recorded source.
    assert back.flip_h and back.fine_source == "loaded"
    assert np.allclose(back.fine, truth, atol=1e-6)
    assert widget._pairs(back) == 4
    assert np.allclose(np.asarray(back.layers[0].affine.affine_matrix), back.world_affine())


def test_drag_to_adjust_keeps_the_manual_transform(widget, tmp_path):
    ref_path, mov_path, _ = _density_pair(tmp_path)
    widget.add_images([ref_path, mov_path])
    _wait(lambda: len(widget.entries) == 2 and not widget._busy)
    mov = widget.entries[1]
    widget.image_list.setCurrentRow(1)

    widget.drag_btn.setChecked(True)
    assert mov.layers[0].mode == "transform"
    moved = np.array([[1.0, 0.0, 30.0], [0.0, 1.0, -12.0], [0.0, 0.0, 1.0]])
    mov.layers[0].affine = moved
    assert np.allclose(np.asarray(mov.mov_lm.affine.affine_matrix), moved)
    widget.drag_btn.setChecked(False)

    assert mov.fine_source == "manual"
    assert np.allclose(mov.world_affine(), moved)
    assert mov.layers[0].mode == "pan_zoom"


def test_fine_align_from_the_widget(widget, tmp_path):
    ref_px, mov_px = 0.5, 0.6
    ref_shape, mov_shape = (700, 700), (560, 560)
    truth = _similarity_yx(mov_px / ref_px, 10.0, 60.0, -20.0)
    ref_pts = _scattered(450, ref_shape, min_sep=28, seed=3)
    mov_pts = apply_affine(np.linalg.inv(truth), ref_pts)
    mov_pts = mov_pts[((mov_pts > 8) & (mov_pts < np.array(mov_shape) - 8)).all(axis=1)]
    tifffile.imwrite(tmp_path / "ref.tif", _dapi(ref_shape, ref_pts, radius=5.0),
                     resolution=(1e4 / ref_px, 1e4 / ref_px), resolutionunit="CENTIMETER")
    tifffile.imwrite(tmp_path / "mov.tif", _he(mov_shape, mov_pts), photometric="rgb",
                     resolution=(1e4 / mov_px, 1e4 / mov_px), resolutionunit="CENTIMETER")
    widget.add_images([tmp_path / "ref.tif", tmp_path / "mov.tif"])
    _wait(lambda: len(widget.entries) == 2 and not widget._busy)
    mov = widget.entries[1]
    widget.image_list.setCurrentRow(1)
    mov.coarse = _similarity_yx(1.0, 0.4, 5.0, -4.0) @ truth      # a seed a few um out
    widget._refresh_controls()

    widget._on_fine()
    _wait(lambda: not widget._busy)

    assert mov.fine_source == "nuclei", widget.status_label.text()
    assert disagreement_px(mov.fine, truth, mov_shape) * ref_px < 0.5
