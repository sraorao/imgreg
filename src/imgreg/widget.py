"""The napari dock widget: images, registration controls, and file I/O.

Modelled on the PALMS H&E registration tab. One image is the **reference**
(its full-resolution pixels are the napari world); every other image is a
**moving** image with its own flips, coarse and fine transforms, and landmark
pair layers. The transform applied to a moving image is ``fit @ flip`` where
``fit`` is the fine transform if there is one, else the coarse one (see
``imgreg.registration`` for the frame rule).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QSlider,
    QSpinBox, QTextEdit, QVBoxLayout, QWidget,
)
from superqt.utils import ensure_main_thread

from imgreg.export import (
    affine_record, combined_affine, export_registered, load_landmarks, load_session,
    save_affine, save_landmarks, save_session,
)
from imgreg.grid import (
    DEFAULT_ANALYSIS_UM, DEFAULT_TILE_UM, available_cpus, default_stains, grid_tissue_mask,
    heatmap_rgba, make_grid, measure_grid, stain_options, stain_unit, tile_values, value_limits,
    write_csv,
)
from imgreg.io import FILE_FILTER, ImageSource, open_image
from imgreg.nuclei import fine_align
from imgreg.registration import (
    BRIGHTFIELD, FLUORESCENCE, LANDMARK_MODELS, MODALITIES, apply_affine, coarse_align,
    compute_landmark_affine, decompose, flip_matrix,
)

REF_LM_COLOR = "cyan"
MOV_LM_COLOR = "red"
GRID_COLOR = "yellow"
HEATMAP_COLORMAP = "inferno"
HEATMAP_OFF = "(off)"


@dataclass
class Entry:
    """One loaded image and its registration state."""

    src: ImageSource
    layers: list = field(default_factory=list)
    modality: str = BRIGHTFIELD
    channel: int = 0
    px_um: float | None = None
    flip_v: bool = False
    flip_h: bool = False
    coarse: np.ndarray | None = None
    fine: np.ndarray | None = None
    fine_source: str | None = None
    model: str = "similarity"
    ref_lm: object = None
    mov_lm: object = None
    summary: str = ""
    opacity: float = 0.7
    #: Stains to measure per grid tile; None means :func:`imgreg.grid.default_stains`.
    stains: list | None = None

    @property
    def name(self) -> str:
        return self.src.name

    def fit(self):
        return self.fine if self.fine is not None else self.coarse

    def world_affine(self) -> np.ndarray:
        return combined_affine(self.fit(), self.src.shape_yx, self.flip_v, self.flip_h)

    def reg_image(self):
        return self.src.reg_image(self.modality, self.channel, self.px_um)

    def chosen_stains(self) -> list[str]:
        options = stain_options(self.src)
        chosen = default_stains(self.src, self.modality) if self.stains is None else self.stains
        return [s for s in options if s in chosen]

    def clear_registration(self):
        self.coarse = None
        self.fine = None
        self.fine_source = None
        self.summary = ""


def _row(*widgets) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        lay.addWidget(x)
    return w


class RegistrationWidget(QWidget):
    """Load images, coarse/fine/manual align them to a reference, save the results."""

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.entries: list[Entry] = []
        self.ref_index = 0
        self._busy = False
        self._drag_links = []
        self._last_dir = str(Path.cwd())
        self.grid = None
        self._grid_layers = []
        self._results = []          # [(label, grid, TileMeasurement, stain)] of the last Measure
        self._heat_layer = None
        self._build_ui()
        self._refresh_controls()

    # ── UI ───────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.setMinimumWidth(400)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        lay = QVBoxLayout(body)

        # Images
        img_box = QGroupBox("Images  (★ = reference)")
        il = QVBoxLayout(img_box)
        self.image_list = QListWidget()
        self.image_list.setMaximumHeight(130)
        # Slide file names are long; keep both ends visible rather than scrolling.
        self.image_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.image_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.image_list.currentRowChanged.connect(self._on_selection_changed)
        il.addWidget(self.image_list)
        self.add_btn = QPushButton("Add image(s)…")
        self.remove_btn = QPushButton("Remove")
        self.set_ref_btn = QPushButton("Set as reference")
        self.add_btn.clicked.connect(self._on_add)
        self.remove_btn.clicked.connect(self._on_remove)
        self.set_ref_btn.clicked.connect(self._on_set_reference)
        il.addWidget(_row(self.add_btn, self.remove_btn, self.set_ref_btn))
        form = QFormLayout()
        self.scene_combo = QComboBox()
        self.scene_combo.currentIndexChanged.connect(self._on_scene_changed)
        self.modality_combo = QComboBox()
        self.modality_combo.addItems(MODALITIES)
        self.modality_combo.currentTextChanged.connect(self._on_modality_changed)
        self.channel_combo = QComboBox()
        self.channel_combo.currentIndexChanged.connect(self._on_channel_changed)
        self.px_spin = QDoubleSpinBox()
        self.px_spin.setDecimals(5)
        self.px_spin.setRange(0.0, 1000.0)
        self.px_spin.setSingleStep(0.01)
        self.px_spin.setSpecialValueText("unknown")
        self.px_spin.setSuffix(" µm/px")
        self.px_spin.valueChanged.connect(self._on_px_changed)
        form.addRow("Scene / series", self.scene_combo)
        form.addRow("Modality", self.modality_combo)
        form.addRow("Nuclear channel", self.channel_combo)
        form.addRow("Pixel size", self.px_spin)
        il.addLayout(form)
        self.info_label = QLabel("")
        self.info_label.setWordWrap(True)
        self.info_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        il.addWidget(self.info_label)
        lay.addWidget(img_box)

        # Registration
        reg_box = QGroupBox("Register selected image to reference")
        rl = QVBoxLayout(reg_box)
        self.flip_v = QCheckBox("Flip vertically")
        self.flip_h = QCheckBox("Flip horizontally")
        self.flip_v.toggled.connect(self._on_flip_changed)
        self.flip_h.toggled.connect(self._on_flip_changed)
        rl.addWidget(_row(self.flip_v, self.flip_h))
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(70)
        self.opacity.valueChanged.connect(self._on_opacity)
        rl.addWidget(_row(QLabel("Opacity"), self.opacity))
        self.coarse_btn = QPushButton("Coarse Align")
        self.fine_btn = QPushButton("Fine Align (nuclei)")
        self.reset_btn = QPushButton("Reset")
        self.coarse_btn.clicked.connect(self._on_coarse)
        self.fine_btn.clicked.connect(self._on_fine)
        self.reset_btn.clicked.connect(self._on_reset)
        rl.addWidget(_row(self.coarse_btn, self.fine_btn, self.reset_btn))
        rl.addWidget(QLabel("Manual"))
        self.add_ref_lm_btn = QPushButton("Add Reference LM")
        self.add_mov_lm_btn = QPushButton("Add Moving LM")
        self.clear_lm_btn = QPushButton("Clear")
        self.add_ref_lm_btn.clicked.connect(lambda: self._start_landmarks(True))
        self.add_mov_lm_btn.clicked.connect(lambda: self._start_landmarks(False))
        self.clear_lm_btn.clicked.connect(self._on_clear_landmarks)
        rl.addWidget(_row(self.add_ref_lm_btn, self.add_mov_lm_btn, self.clear_lm_btn))
        self.model_combo = QComboBox()
        self.model_combo.addItems(LANDMARK_MODELS)
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        self.register_btn = QPushButton("Compute Registration")
        self.register_btn.clicked.connect(self._on_register)
        rl.addWidget(_row(QLabel("Model"), self.model_combo, self.register_btn))
        self.drag_btn = QPushButton("Drag to adjust")
        self.drag_btn.setCheckable(True)
        self.drag_btn.toggled.connect(self._on_drag_toggled)
        rl.addWidget(self.drag_btn)
        self.summary = QTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setFontFamily("monospace")
        self.summary.setMinimumHeight(140)
        rl.addWidget(self.summary)
        lay.addWidget(reg_box)

        # Grid and stain intensity
        grid_box = QGroupBox("Grid && stain intensity")
        gl = QVBoxLayout(grid_box)
        gform = QFormLayout()
        self.tile_spin = QDoubleSpinBox()
        self.tile_spin.setDecimals(1)
        self.tile_spin.setRange(10.0, 10000.0)
        self.tile_spin.setSingleStep(50.0)
        self.tile_spin.setValue(DEFAULT_TILE_UM)
        self.tile_spin.setSuffix(" µm")
        self.tile_spin.setToolTip("Tile side, in microns of the reference image")
        gform.addRow("Tile size", self.tile_spin)
        self.analysis_spin = QDoubleSpinBox()
        self.analysis_spin.setDecimals(2)
        self.analysis_spin.setRange(0.0, 100.0)
        self.analysis_spin.setSingleStep(0.25)
        self.analysis_spin.setSpecialValueText("full resolution")
        self.analysis_spin.setValue(DEFAULT_ANALYSIS_UM)
        self.analysis_spin.setSuffix(" µm/px")
        self.analysis_spin.setToolTip(
            "Resolution the tile means are computed at (0 = full resolution)")
        gform.addRow("Analysis resolution", self.analysis_spin)
        self.cpu_spin = QSpinBox()
        self.cpu_spin.setRange(1, available_cpus())
        self.cpu_spin.setValue(available_cpus())
        self.cpu_spin.setToolTip("Worker processes used to measure the tiles")
        gform.addRow("CPUs", self.cpu_spin)
        gl.addLayout(gform)
        self.tissue_only = QCheckBox("Tissue tiles only")
        self.tissue_only.setChecked(True)
        self.tissue_only.setToolTip("Drop tiles with no tissue in the reference image")
        gl.addWidget(self.tissue_only)
        self.create_grid_btn = QPushButton("Create Grid")
        self.clear_grid_btn = QPushButton("Clear Grid")
        self.create_grid_btn.clicked.connect(self._on_create_grid)
        self.clear_grid_btn.clicked.connect(self._on_clear_grid)
        gl.addWidget(_row(self.create_grid_btn, self.clear_grid_btn))
        gl.addWidget(QLabel("Stains to measure in the selected image"))
        self.stain_list = QListWidget()
        self.stain_list.setMaximumHeight(110)
        self.stain_list.itemChanged.connect(self._on_stain_toggled)
        gl.addWidget(self.stain_list)
        self.measure_btn = QPushButton("Measure && Export CSV…")
        self.measure_btn.clicked.connect(self._on_measure)
        gl.addWidget(self.measure_btn)
        self.heat_combo = QComboBox()
        self.heat_combo.setToolTip("Colour the grid by the mean of this image and stain")
        self.heat_combo.currentIndexChanged.connect(self._on_heatmap_changed)
        gl.addWidget(_row(QLabel("Heat map"), self.heat_combo))
        self.heat_legend = QLabel("")
        self.heat_legend.setVisible(False)
        self.heat_range_label = QLabel("")
        gl.addWidget(_row(self.heat_legend, self.heat_range_label))
        lay.addWidget(grid_box)

        # Files
        io_box = QGroupBox("Save / load")
        fl = QVBoxLayout(io_box)
        self.save_lm_btn = QPushButton("Save Landmarks…")
        self.load_lm_btn = QPushButton("Load Landmarks…")
        self.save_lm_btn.clicked.connect(self._on_save_landmarks)
        self.load_lm_btn.clicked.connect(self._on_load_landmarks)
        fl.addWidget(_row(self.save_lm_btn, self.load_lm_btn))
        self.save_affine_btn = QPushButton("Save Affine…")
        self.export_btn = QPushButton("Export Registered…")
        self.save_affine_btn.clicked.connect(self._on_save_affine)
        self.export_btn.clicked.connect(self._on_export)
        fl.addWidget(_row(self.save_affine_btn, self.export_btn))
        self.save_session_btn = QPushButton("Save Session…")
        self.load_session_btn = QPushButton("Load Session…")
        self.save_session_btn.clicked.connect(self._on_save_session)
        self.load_session_btn.clicked.connect(self._on_load_session)
        fl.addWidget(_row(self.save_session_btn, self.load_session_btn))
        lay.addWidget(io_box)

        self.status_label = QLabel("Add images to begin. The first becomes the reference.")
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)
        lay.addStretch(1)

    # ── helpers ──────────────────────────────────────────────────────────

    @ensure_main_thread
    def _status(self, text: str):
        self.status_label.setText(text)
        self.viewer.status = text

    def _progress(self, prefix):
        return lambda msg: self._status(f"{prefix}: {msg}")

    @property
    def reference(self) -> Entry | None:
        return self.entries[self.ref_index] if self.entries else None

    def current(self) -> Entry | None:
        row = self.image_list.currentRow()
        return self.entries[row] if 0 <= row < len(self.entries) else None

    def current_moving(self) -> Entry | None:
        e = self.current()
        return e if e is not None and e is not self.reference else None

    def _ask_path(self, save: bool, title: str, default_name: str = "", filt: str = FILE_FILTER):
        start = str(Path(self._last_dir) / default_name) if default_name else self._last_dir
        if save:
            path, _ = QFileDialog.getSaveFileName(self, title, start, filt)
        else:
            path, _ = QFileDialog.getOpenFileName(self, title, start, filt)
        if path:
            self._last_dir = str(Path(path).parent)
        return path

    def _set_busy(self, busy: bool):
        self._busy = busy
        self._refresh_controls()

    def _refresh_list(self):
        row = self.image_list.currentRow()
        self.image_list.blockSignals(True)
        self.image_list.clear()
        for i, e in enumerate(self.entries):
            if i == self.ref_index:
                tag = "★ "
            elif e.fine_source:
                tag = f"✓ [{e.fine_source}] "
            elif e.coarse is not None:
                tag = "✓ [coarse] "
            else:
                tag = "   "
            self.image_list.addItem(f"{tag}{e.name}")
        self.image_list.blockSignals(False)
        if self.entries:
            self.image_list.setCurrentRow(min(max(row, 0), len(self.entries) - 1))

    def _refresh_controls(self):
        e = self.current()
        mov = self.current_moving()
        idle = not self._busy
        has = e is not None
        for w in (self.remove_btn, self.scene_combo, self.modality_combo, self.px_spin):
            w.setEnabled(has and idle)
        self.set_ref_btn.setEnabled(has and idle and e is not self.reference)
        self.channel_combo.setEnabled(has and idle and e.src.n_channels > 1
                                      and e.modality == FLUORESCENCE)
        for w in (self.flip_v, self.flip_h, self.opacity, self.coarse_btn, self.reset_btn,
                  self.add_ref_lm_btn, self.add_mov_lm_btn, self.clear_lm_btn,
                  self.model_combo, self.drag_btn, self.load_lm_btn):
            w.setEnabled(mov is not None and idle)
        self.drag_btn.setEnabled(mov is not None and (idle or self.drag_btn.isChecked()))
        self.fine_btn.setEnabled(mov is not None and idle and mov.fit() is not None)
        n = self._pairs(mov)
        self.register_btn.setEnabled(mov is not None and idle and n >= 3)
        self.save_lm_btn.setEnabled(mov is not None and idle and n >= 1)
        self.save_affine_btn.setEnabled(mov is not None and idle)
        self.export_btn.setEnabled(idle and any(x is not self.reference for x in self.entries))
        self.save_session_btn.setEnabled(idle and bool(self.entries))
        self.create_grid_btn.setEnabled(idle and self.reference is not None)
        self.clear_grid_btn.setEnabled(idle and self.grid is not None)
        self.measure_btn.setEnabled(idle and self.grid is not None)
        self.heat_combo.setEnabled(bool(self._results))
        self.stain_list.setEnabled(has and idle)
        self.load_session_btn.setEnabled(idle)
        self.add_btn.setEnabled(idle)

    @staticmethod
    def _pairs(e: Entry | None) -> int:
        if e is None or e.ref_lm is None or e.mov_lm is None:
            return 0
        return min(len(e.ref_lm.data), len(e.mov_lm.data))

    # ── loading images ───────────────────────────────────────────────────

    def add_images(self, paths, on_done=None):
        """Open *paths* in a worker thread and add them in order."""
        paths = [str(p) for p in paths]
        if not paths:
            return
        self._status(f"Opening {len(paths)} image(s)…")
        self._set_busy(True)

        @thread_worker
        def work():
            out = []
            for p in paths:
                try:
                    out.append((p, open_image(p)))
                except Exception as exc:        # reported, not fatal for the rest
                    out.append((p, exc))
            return out

        def done(results):
            self._set_busy(False)
            errors = []
            for p, res in results:
                if isinstance(res, Exception):
                    errors.append(f"{Path(p).name}: {res}")
                else:
                    self._add_entry(res)
            if errors:
                QMessageBox.warning(self, "Could not open", "\n".join(errors))
            if on_done is not None:
                on_done()
            self._refresh_list()
            self._refresh_controls()

        worker = work()
        worker.returned.connect(done)
        worker.errored.connect(lambda exc: (self._set_busy(False),
                                            self._status(f"Open failed: {exc}")))
        worker.start()

    def _add_entry(self, src: ImageSource) -> Entry:
        e = Entry(src=src, modality=src.default_modality(),
                  channel=src.default_nuclear_channel(), px_um=src.pixel_size_um)
        self.entries.append(e)
        is_ref = len(self.entries) == 1
        if is_ref:
            self.ref_index = 0
            e.opacity = 1.0
        self._add_layers(e)
        if not is_ref:
            self._ensure_landmark_layers(e)
        self._apply(e)
        if is_ref:
            self.viewer.reset_view()
        note = f" ({'; '.join(src.notes)})" if src.notes else ""
        self._status(f"Loaded {src.describe()}{note}")
        self._refresh_list()
        self.image_list.setCurrentRow(len(self.entries) - 1)
        return e

    def _add_layers(self, e: Entry):
        src = e.src
        kw = dict(multiscale=True, opacity=e.opacity)
        if src.rgb:
            layers = [self.viewer.add_image(src.pyramid, rgb=True, name=src.name,
                                            blending="translucent", **kw)]
        elif src.channel_axis is None:
            layers = [self.viewer.add_image(src.pyramid, name=src.name, colormap="gray",
                                            blending="additive", **kw)]
        else:
            names = [f"{src.name} [{c}]" for c in src.channel_names]
            layers = self.viewer.add_image(src.pyramid, channel_axis=src.channel_axis,
                                           name=names, blending="additive", **kw)
            layers = list(layers)
        e.layers = layers

    def _remove_layers(self, e: Entry):
        for layer in e.layers + [e.ref_lm, e.mov_lm]:
            if layer is not None and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        e.layers, e.ref_lm, e.mov_lm = [], None, None

    def _apply(self, e: Entry):
        """Place an entry's layers (and its moving landmarks) in the reference frame."""
        affine = np.eye(3) if e is self.reference else e.world_affine()
        for layer in e.layers:
            layer.affine = affine
        if e.mov_lm is not None:
            e.mov_lm.affine = affine

    # ── landmark layers ──────────────────────────────────────────────────

    def _lm_size(self) -> float:
        ref = self.reference
        return float(np.clip(max(ref.src.shape_yx) / 150.0, 8, 400)) if ref else 20.0

    def _ensure_landmark_layers(self, e: Entry):
        if e.ref_lm is not None:
            return
        size = self._lm_size()
        common = dict(size=size, symbol="cross", border_width=0.1,
                      border_width_is_relative=True, features={"n": np.array([], dtype=int)},
                      text={"string": "{n}", "size": 12, "anchor": "upper_left",
                            "translation": [-size / 2, size / 2]})
        e.ref_lm = self.viewer.add_points(np.empty((0, 2)), name=f"LM ref ← {e.name}",
                                          face_color=REF_LM_COLOR, border_color=REF_LM_COLOR,
                                          **common)
        e.mov_lm = self.viewer.add_points(np.empty((0, 2)), name=f"LM {e.name}",
                                          face_color=MOV_LM_COLOR, border_color=MOV_LM_COLOR,
                                          **common)
        for layer in (e.ref_lm, e.mov_lm):
            layer.text.color = layer.face_color[0] if len(layer.face_color) else "yellow"
            layer.feature_defaults = {"n": 0}
            layer.events.data.connect(lambda ev, lyr=layer: self._on_lm_changed(lyr))
        self._apply(e)

    def _on_lm_changed(self, layer):
        # Renumber so that pair k shows "k" in both layers.
        n = len(layer.data)
        if len(layer.features) != n or (n and layer.features["n"].tolist() != list(range(1, n + 1))):
            layer.features = {"n": np.arange(1, n + 1)}
        self._refresh_controls()

    def _show_landmarks_of(self, e: Entry | None):
        for x in self.entries:
            for layer in (x.ref_lm, x.mov_lm):
                if layer is not None:
                    layer.visible = x is e

    def _start_landmarks(self, reference: bool):
        e = self.current_moving()
        if e is None:
            return
        self._ensure_landmark_layers(e)
        layer = e.ref_lm if reference else e.mov_lm
        layer.visible = True
        self.viewer.layers.selection.active = layer
        layer.mode = "add"
        which = "reference" if reference else f"moving image ({e.name})"
        self._status(f"Click a feature on the {which}. Press the other button to switch.")

    def _on_clear_landmarks(self):
        e = self.current_moving()
        if e is None:
            return
        for layer in (e.ref_lm, e.mov_lm):
            if layer is not None:
                layer.selected_data = set()
                layer.data = np.empty((0, 2))
        if e.fine_source == "landmarks":
            e.fine, e.fine_source = None, None
            self._apply(e)
        self._status("Landmarks cleared")
        self._refresh_list()
        self._refresh_controls()

    def _on_model_changed(self, text):
        e = self.current_moving()
        if e is not None:
            e.model = text

    def _on_register(self):
        e = self.current_moving()
        n = self._pairs(e)
        if e is None or n < 3:
            self._status("Need at least 3 landmark pairs")
            return
        ref_pts = np.asarray(e.ref_lm.data[:n], dtype=np.float64)
        # Clicked points are unflipped layer coordinates; the fit takes them in
        # the flipped frame, so that fit @ flip maps them onto the reference.
        flip = flip_matrix(e.src.shape_yx, e.flip_v, e.flip_h)
        mov_pts = apply_affine(flip, np.asarray(e.mov_lm.data[:n], dtype=np.float64))
        try:
            affine, residuals = compute_landmark_affine(ref_pts, mov_pts, model=e.model)
        except ValueError as exc:
            self._status(f"Registration failed: {exc}")
            return
        e.fine, e.fine_source = affine, "landmarks"
        self._apply(e)
        px = self.reference.px_um
        unit = (lambda r: f"{r:.1f} px ({r * px:.2f} um)") if px else (lambda r: f"{r:.1f} px")
        d = decompose(affine)
        lines = [f"Landmark registration: {n} pairs, {e.model}",
                 f"Mean residual: {unit(residuals.mean())}",
                 f"Max  residual: {unit(residuals.max())}", ""]
        lines += [f"  pair {i + 1}: {unit(r)}" for i, r in enumerate(residuals)]
        lines += ["", f"Scale {d['scale']:.4f}, rotation {d['rotation_deg']:.2f} deg"]
        e.summary = "\n".join(lines)
        self.summary.setPlainText(e.summary)
        self._status(f"Registered from {n} landmarks (mean residual {unit(residuals.mean())})")
        self._refresh_list()
        self._refresh_controls()

    # ── selection and per-image settings ─────────────────────────────────

    def _on_selection_changed(self, _row):
        e = self.current()
        if self.drag_btn.isChecked():
            self.drag_btn.setChecked(False)
        widgets = (self.scene_combo, self.modality_combo, self.channel_combo, self.px_spin,
                   self.flip_v, self.flip_h, self.opacity, self.model_combo)
        for w in widgets:
            w.blockSignals(True)
        try:
            self.scene_combo.clear()
            self.channel_combo.clear()
            if e is not None:
                self.scene_combo.addItems(e.src.scene_names)
                self.scene_combo.setCurrentIndex(e.src.scene)
                self.modality_combo.setCurrentText(e.modality)
                self.channel_combo.addItems(e.src.channel_names)
                self.channel_combo.setCurrentIndex(min(e.channel, e.src.n_channels - 1))
                self.px_spin.setValue(e.px_um or 0.0)
                self.flip_v.setChecked(e.flip_v)
                self.flip_h.setChecked(e.flip_h)
                self.opacity.setValue(int(round(e.opacity * 100)))
                self.model_combo.setCurrentText(e.model)
                role = "reference" if e is self.reference else "moving"
                self.info_label.setText(f"{role}: {e.src.describe()}")
                self.summary.setPlainText(
                    e.summary if e is not self.reference else
                    "This is the reference image. Select another image to register it.")
            else:
                self.info_label.setText("")
                self.summary.clear()
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._fill_stain_list()
        self._show_landmarks_of(self.current_moving())
        self._refresh_controls()

    def _on_scene_changed(self, index):
        e = self.current()
        if e is None or index < 0 or index == e.src.scene:
            return
        try:
            src = open_image(e.src.path, scene=index)
        except Exception as exc:
            self._status(f"Could not open scene {index}: {exc}")
            return
        self._remove_layers(e)
        e.src.close()
        e.src = src
        e.modality, e.channel, e.px_um = (src.default_modality(), src.default_nuclear_channel(),
                                          src.pixel_size_um)
        e.flip_v = e.flip_h = False
        e.stains = None
        e.clear_registration()
        if e is self.reference:
            self._clear_grid()
        self._add_layers(e)
        if e is not self.reference:
            self._ensure_landmark_layers(e)
        self._apply(e)
        self._refresh_list()
        self._on_selection_changed(self.image_list.currentRow())
        self._status(f"Switched to scene {index}: {src.describe()}")

    def _on_modality_changed(self, text):
        e = self.current()
        if e is not None:
            e.modality = text
            self._fill_stain_list()
            self._refresh_controls()

    def _on_channel_changed(self, index):
        e = self.current()
        if e is not None and index >= 0:
            e.channel = index

    def _on_px_changed(self, value):
        e = self.current()
        if e is not None:
            e.px_um = float(value) if value > 0 else None
            if e is self.reference and self.grid is not None:
                # The grid's tiles were sized with the old pixel size.
                self._clear_grid()
                self._status("Reference pixel size changed — grid cleared; create it again")
                self._refresh_controls()

    def _on_opacity(self, value):
        e = self.current()
        if e is None:
            return
        e.opacity = value / 100.0
        for layer in e.layers:
            layer.opacity = e.opacity

    def _on_flip_changed(self, _checked=None):
        e = self.current_moving()
        if e is None:
            return
        e.flip_v, e.flip_h = self.flip_v.isChecked(), self.flip_h.isChecked()
        # A fit was made for the orientation that has just changed.
        had = e.fit() is not None
        e.clear_registration()
        self._apply(e)
        self.summary.clear()
        self._status("Flip changed" + (" — registration cleared; align again" if had else ""))
        self._refresh_list()
        self._refresh_controls()

    def _on_reset(self):
        e = self.current_moving()
        if e is None:
            return
        e.clear_registration()
        self._apply(e)
        self.summary.clear()
        self._status(f"Registration of {e.name} reset")
        self._refresh_list()
        self._refresh_controls()

    # ── adding / removing / reference ────────────────────────────────────

    def _on_add(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add images", self._last_dir, FILE_FILTER)
        if paths:
            self._last_dir = str(Path(paths[0]).parent)
            self.add_images(paths)

    def _any_registered(self) -> bool:
        return any(e.fit() is not None or self._pairs(e) for e in self.entries
                   if e is not self.reference)

    def _confirm(self, text) -> bool:
        return QMessageBox.question(self, "imgreg", text) == QMessageBox.StandardButton.Yes

    def _reset_all_registrations(self):
        for e in self.entries:
            e.clear_registration()
            e.flip_v = e.flip_h = False
            for layer in (e.ref_lm, e.mov_lm):
                if layer is not None and layer in self.viewer.layers:
                    self.viewer.layers.remove(layer)
            e.ref_lm = e.mov_lm = None
            if e is not self.reference:
                self._ensure_landmark_layers(e)
            self._apply(e)

    def _on_set_reference(self):
        e = self.current()
        if e is None or e is self.reference:
            return
        if self._any_registered() and not self._confirm(
                "Changing the reference clears every registration and landmark. Continue?"):
            return
        self.ref_index = self.entries.index(e)
        self._clear_grid()
        e.opacity = 1.0
        for layer in e.layers:
            layer.opacity = 1.0
        self._reset_all_registrations()
        self._refresh_list()
        self._on_selection_changed(self.image_list.currentRow())
        self.viewer.reset_view()
        self._status(f"{e.name} is now the reference")

    def _on_remove(self):
        e = self.current()
        if e is None:
            return
        removing_ref = e is self.reference
        if removing_ref and len(self.entries) > 1 and self._any_registered() and not self._confirm(
                "Removing the reference clears every registration. Continue?"):
            return
        self._remove_layers(e)
        e.src.close()
        idx = self.entries.index(e)
        self.entries.remove(e)
        if removing_ref:
            self._clear_grid()
            self.ref_index = 0
            if self.entries:
                self._reset_all_registrations()
        elif idx < self.ref_index:
            self.ref_index -= 1
        self._refresh_list()
        self._on_selection_changed(self.image_list.currentRow())
        self._status(f"Removed {e.name}")

    # ── automatic alignment ──────────────────────────────────────────────

    def _run(self, label, fn, on_done):
        """Run *fn* in a worker with the controls locked; *on_done* gets its result."""
        self._set_busy(True)
        self._status(f"{label}…")

        @thread_worker
        def work():
            return fn()

        def done(result):
            self._set_busy(False)
            on_done(result)

        def failed(exc):
            self._set_busy(False)
            self._status(f"{label} failed: {exc}")
            self.summary.setPlainText(f"{label} could not run.\n{exc}")

        worker = work()
        worker.returned.connect(done)
        worker.errored.connect(failed)
        worker.start()

    def _on_coarse(self):
        e = self.current_moving()
        if e is None:
            return
        ref, mov = self.reference.reg_image(), e.reg_image()
        flip_v, flip_h = e.flip_v, e.flip_h

        def done(result):
            if e not in self.entries:
                return
            if result.mirrored:
                # The search ran on the image as already flipped; what it found
                # is one further reflection, carried as a toggle of Flip H.
                e.flip_h = not flip_h
                with _blocked(self.flip_h):
                    self.flip_h.setChecked(e.flip_h)
            e.coarse, e.fine, e.fine_source = result.affine_3x3_yx, None, None
            self._apply(e)
            confidence = "" if result.confident else " — LOW CONFIDENCE, check the overlay"
            e.summary = ("Coarse alignment\n" + result.summary()
                         + "\n\nRefine with Fine Align (nuclei), or place landmarks.")
            if self.current() is e:
                self.summary.setPlainText(e.summary)
            self._status(f"Coarse aligned {e.name}: scale {result.scale:.4f}, "
                         f"{result.rotation_deg:.1f} deg"
                         f"{', mirrored' if result.mirrored else ''}, "
                         f"match {result.score:.2f}{confidence}")
            self._refresh_list()
            self._refresh_controls()

        self._run("Coarse Align",
                  lambda: coarse_align(ref, mov, flip_v, flip_h, progress=self._progress("Coarse")),
                  done)

    def _on_fine(self):
        e = self.current_moving()
        if e is None or e.fit() is None:
            self._status("Run Coarse Align (or place landmarks) first — Fine Align needs a start")
            return
        ref, mov = self.reference.reg_image(), e.reg_image()
        if not ref.pixel_size_um:
            QMessageBox.information(
                self, "Pixel size needed",
                "Fine Align needs the reference image's pixel size (µm/px). "
                "Select the reference and set it in the Images panel.")
            return
        seed = e.fit().copy()
        flip_v, flip_h = e.flip_v, e.flip_h

        def done(result):
            if e not in self.entries:
                return
            e.fine, e.fine_source = result.affine_3x3_yx, "nuclei"
            self._apply(e)
            confidence = "" if result.confident else " — LOW CONFIDENCE, check the overlay"
            e.summary = "Fine alignment from nuclei\n" + result.summary()
            if self.current() is e:
                self.summary.setPlainText(e.summary)
            self._status(f"Fine aligned {e.name} on {result.n_matched:,} nuclei "
                         f"(median residual {result.median_residual_um:.2f} um, "
                         f"enrichment {result.enrichment:.1f}x){confidence}")
            self._refresh_list()
            self._refresh_controls()

        self._run("Fine Align",
                  lambda: fine_align(ref, mov, seed, flip_v, flip_h,
                                     progress=self._progress("Fine")),
                  done)

    # ── drag to adjust (napari transform mode) ───────────────────────────

    def _on_drag_toggled(self, checked):
        e = self.current_moving()
        if e is None or not e.layers:
            if checked:
                self.drag_btn.setChecked(False)
            return
        lead = e.layers[0]
        if checked:
            try:
                self.viewer.layers.selection.active = lead
                lead.mode = "transform"
            except Exception as exc:
                self._status(f"Transform mode unavailable: {exc}")
                with _blocked(self.drag_btn):
                    self.drag_btn.setChecked(False)
                return

            def follow(_event=None):
                m = np.asarray(lead.affine.affine_matrix)
                for layer in e.layers[1:] + [e.mov_lm]:
                    if layer is not None:
                        layer.affine = m

            lead.events.affine.connect(follow)
            self._drag_links = [(lead, follow)]
            self._status("Drag / rotate the moving image; press 'Drag to adjust' again to keep it")
        else:
            for layer, cb in self._drag_links:
                try:
                    layer.events.affine.disconnect(cb)
                except (TypeError, ValueError, RuntimeError):
                    pass
                layer.mode = "pan_zoom"
            self._drag_links = []
            world = np.asarray(lead.affine.affine_matrix)
            flip = flip_matrix(e.src.shape_yx, e.flip_v, e.flip_h)
            fit = world @ np.linalg.inv(flip)
            if not np.allclose(world, e.world_affine()):
                e.fine, e.fine_source = fit, "manual"
                d = decompose(fit)
                e.summary = (f"Manual adjustment\nScale {d['scale']:.4f}, "
                             f"rotation {d['rotation_deg']:.2f} deg")
                self.summary.setPlainText(e.summary)
                self._status("Manual adjustment kept")
            self._apply(e)
            self._refresh_list()
        self._refresh_controls()

    # ── grid and stain intensity ─────────────────────────────────────────

    def _fill_stain_list(self):
        e = self.current()
        with _blocked(self.stain_list):
            self.stain_list.clear()
            if e is None:
                return
            chosen = set(e.chosen_stains())
            for name in stain_options(e.src):
                item = QListWidgetItem(name)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if name in chosen
                                   else Qt.CheckState.Unchecked)
                self.stain_list.addItem(item)

    def _on_stain_toggled(self, _item=None):
        e = self.current()
        if e is None:
            return
        e.stains = [self.stain_list.item(i).text() for i in range(self.stain_list.count())
                    if self.stain_list.item(i).checkState() == Qt.CheckState.Checked]

    def _clear_grid(self):
        self._clear_heatmap()
        for layer in self._grid_layers:
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self._grid_layers = []
        self.grid = None

    def _clear_heatmap(self):
        """Forget the last measurement and remove its heat map."""
        self._results = []
        with _blocked(self.heat_combo):
            self.heat_combo.clear()
        self._show_heatmap(None)

    def _set_results(self, grid, measured):
        """Offer every measured (image, stain) as a heat map; show the first."""
        self._results = [(f"{m.name} — {stain}", grid, m, stain)
                         for m in measured for stain in m.sums]
        with _blocked(self.heat_combo):
            self.heat_combo.clear()
            self.heat_combo.addItems([HEATMAP_OFF] + [r[0] for r in self._results])
            self.heat_combo.setCurrentIndex(1 if self._results else 0)
        self._on_heatmap_changed(self.heat_combo.currentIndex())

    def _on_heatmap_changed(self, index):
        i = index - 1                                   # item 0 is "(off)"
        self._show_heatmap(self._results[i] if 0 <= i < len(self._results) else None)
        self._refresh_controls()

    def _show_heatmap(self, result):
        """Colour the grid by one (image, stain) result, or go back to the plain grid."""
        from napari.layers import Image
        from napari.utils.colormaps import ensure_colormap

        if self._heat_layer is not None and self._heat_layer in self.viewer.layers:
            self.viewer.layers.remove(self._heat_layer)
        self._heat_layer = None
        tint, outline, ids = (self._grid_layers + [None, None, None])[:3]
        if result is None or result[1] is not self.grid or tint is None:
            if tint is not None:
                tint.visible = True
                ids.features = ids.features.assign(value=np.nan)
                ids.text.string = "{tile}"
            self.heat_legend.setVisible(False)
            self.heat_range_label.setText("")
            return
        label, grid, m, stain = result
        values = tile_values(grid, m, stain)
        lo, hi = value_limits(values)
        cmap = ensure_colormap(HEATMAP_COLORMAP)
        rgba = heatmap_rgba(values, cmap.map, (lo, hi))
        self._heat_layer = Image(
            rgba, rgb=True, name=f"Heat map: {label}", blending="translucent",
            scale=(grid.tile_px, grid.tile_px),
            translate=(grid.tile_px / 2 - 0.5, grid.tile_px / 2 - 0.5))
        # Below the grid lines, so the tile edges stay visible.
        self.viewer.layers.insert(self.viewer.layers.index(outline), self._heat_layer)
        tint.visible = False
        kept = grid.kept_tiles()
        ids.features = ids.features.assign(value=[values[r, c] for r, c in kept])
        ids.text.string = "{tile}: {value:.4g}"
        self._set_legend(cmap, lo, hi, stain_unit(stain))

    def _set_legend(self, cmap, lo, hi, unit):
        from qtpy.QtGui import QImage, QPixmap

        w, h = 160, 12
        ramp = (np.asarray(cmap.map(np.linspace(0, 1, w)))[:, :4] * 255).astype(np.uint8)
        img = np.ascontiguousarray(np.broadcast_to(ramp[None], (h, w, 4)))
        qimg = QImage(img.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
        self.heat_legend.setPixmap(QPixmap.fromImage(qimg))
        self.heat_legend.setToolTip(f"{lo:.4g} – {hi:.4g} {unit} (1st–99th percentile)")
        self.heat_range_label.setText(f"{lo:.4g}  →  {hi:.4g} {unit}")
        self.heat_legend.setVisible(True)

    def _on_clear_grid(self):
        self._clear_grid()
        self._status("Grid cleared")
        self._refresh_controls()

    def _on_create_grid(self, _checked=False, on_done=None):
        ref = self.reference
        if ref is None:
            return
        if not ref.px_um:
            QMessageBox.information(
                self, "Pixel size needed",
                "The grid is sized in microns, so it needs the reference image's pixel "
                "size (µm/px). Select the reference and set it in the Images panel.")
            return
        tile_um, tissue_only = self.tile_spin.value(), self.tissue_only.isChecked()
        src, modality, px = ref.src, ref.modality, ref.px_um

        def build():
            tissue = grid_tissue_mask(src, modality) if tissue_only else None
            return make_grid(src.shape_yx, px, tile_um, tissue=tissue)

        def done(grid):
            if self.reference is not ref:
                return
            if grid.n_kept == 0:
                self._status("No tissue found in the reference — untick 'Tissue tiles only'")
                return
            self._show_grid(grid)
            self._status(f"Grid of {grid.tile_um:g} µm tiles ({grid.tile_px:.1f} px): "
                         f"{grid.n_kept} of {grid.n_rows * grid.n_cols} tiles measured")
            self._refresh_controls()
            if on_done is not None:
                on_done()

        self._run("Create Grid", build, done)

    def _show_grid(self, grid):
        from napari.utils.colormaps import DirectLabelColormap

        self._clear_grid()
        self.grid = grid
        h, w = grid.ref_shape_yx
        # Reference pixel i spans world [i - 0.5, i + 0.5]; tile edges sit between pixels.
        ys = [grid.bounds(r, 0)[0] - 0.5 for r in range(grid.n_rows)] + [h - 0.5]
        xs = [grid.bounds(0, c)[1] - 0.5 for c in range(grid.n_cols)] + [w - 0.5]
        lines = ([np.array([[y, -0.5], [y, w - 0.5]]) for y in ys]
                 + [np.array([[-0.5, x], [h - 0.5, x]]) for x in xs])
        width = max(1.0, grid.tile_px / 60.0)
        tiles = self.viewer.add_labels(
            grid.keep.astype(np.uint8), name="Grid tiles", opacity=0.25,
            scale=(grid.tile_px, grid.tile_px),
            translate=(grid.tile_px / 2 - 0.5, grid.tile_px / 2 - 0.5),
            colormap=DirectLabelColormap(color_dict={None: "transparent", 0: "transparent",
                                                     1: GRID_COLOR}))
        outline = self.viewer.add_shapes(lines, shape_type="line", name="Grid",
                                         edge_color=GRID_COLOR, edge_width=width)
        kept = grid.kept_tiles()
        centres = np.array([[(grid.bounds(r, c)[0] + grid.bounds(r, c)[2]) / 2 - 0.5,
                             (grid.bounds(r, c)[1] + grid.bounds(r, c)[3]) / 2 - 0.5]
                            for r, c in kept]).reshape(-1, 2)
        ids = self.viewer.add_points(
            centres, name="Grid IDs", size=width, face_color=GRID_COLOR, border_width=0,
            features={"tile": [grid.tile_id(r, c) for r, c in kept]},
            text={"string": "{tile}", "size": 9, "color": GRID_COLOR}, visible=False)
        self._grid_layers = [tiles, outline, ids]
        for layer in self._grid_layers:
            layer.editable = False
        self.viewer.layers.selection.active = self.reference.layers[0] \
            if self.reference and self.reference.layers else None

    def _on_measure(self):
        grid, ref = self.grid, self.reference
        if grid is None or ref is None:
            return
        jobs, skipped, unstained = [], [], []
        for e in [ref] + [x for x in self.entries if x is not ref]:
            if e is not ref and e.fit() is None:
                skipped.append(e.name)
                continue
            stains = e.chosen_stains()
            if not stains:
                unstained.append(e.name)
                continue
            combined = np.eye(3) if e is ref else e.world_affine()
            jobs.append((e.name, e.src, combined, stains))
        if not jobs:
            self._status("Nothing to measure: tick at least one stain on a registered image")
            return
        default = f"{Path(ref.name).stem.replace('.ome', '')}_grid_intensity.csv"
        path = self._ask_path(True, "Export grid intensities", default, "CSV (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        analysis_um = self.analysis_spin.value()
        cpus = self.cpu_spin.value()
        last = [-1]

        def progress(done, total):
            pct = int(100 * done / max(total, 1))
            if pct != last[0]:
                last[0] = pct
                self._status(f"Measuring tiles: {pct}%")

        def run():
            measured = measure_grid(grid, jobs, analysis_um, progress=progress, workers=cpus)
            return measured, write_csv(path, grid, measured)

        def done(result):
            measured, n_rows = result
            res = "full resolution" if analysis_um <= 0 else f"{analysis_um:g} µm/px"
            lines = [f"Grid intensities: {grid.n_kept} tiles of {grid.tile_um:g} µm, "
                     f"measured at {res} on {cpus} CPU{'s' if cpus > 1 else ''}", ""]
            lines += [f"  {name}: {', '.join(stains)}" for name, _, _, stains in jobs]
            if skipped:
                lines += ["", "Skipped (not registered): " + ", ".join(skipped)]
            if unstained:
                lines += ["", "Skipped (no stain ticked): " + ", ".join(unstained)]
            lines += ["", f"{n_rows} rows written to {path}"]
            self.summary.setPlainText("\n".join(lines))
            self._status(f"Wrote {n_rows} rows to {Path(path).name}")
            if self.grid is grid:
                self._set_results(grid, measured)

        self._run("Measure", run, done)

    # ── landmarks files ──────────────────────────────────────────────────

    def _on_save_landmarks(self):
        e = self.current_moving()
        n = self._pairs(e)
        if e is None or n == 0:
            return
        default = f"{Path(e.name).stem}_landmarks.json"
        path = self._ask_path(True, "Save landmarks", default, "JSON (*.json)")
        if not path:
            return
        flip = flip_matrix(e.src.shape_yx, e.flip_v, e.flip_h)
        save_landmarks(path, np.asarray(e.ref_lm.data[:n]),
                       apply_affine(flip, np.asarray(e.mov_lm.data[:n])),
                       fit_affine_yx=e.fit(), flip_v=e.flip_v, flip_h=e.flip_h,
                       reference_file=self.reference.name, moving_file=e.name, model=e.model)
        self._status(f"Saved {n} landmark pairs to {Path(path).name}")

    def _on_load_landmarks(self):
        e = self.current_moving()
        if e is None:
            return
        path = self._ask_path(False, "Load landmarks", "", "JSON (*.json);;All files (*)")
        if not path:
            return
        try:
            data = load_landmarks(path)
        except Exception as exc:
            self._status(f"Could not load landmarks: {exc}")
            return
        self._ensure_landmark_layers(e)
        e.flip_v, e.flip_h = data["flip_v"], data["flip_h"]
        with _blocked(self.flip_v), _blocked(self.flip_h):
            self.flip_v.setChecked(e.flip_v)
            self.flip_h.setChecked(e.flip_h)
        # Stored in the flipped frame; the layer wants unflipped coordinates.
        # A flip is an involution, so the same matrix converts back.
        flip = flip_matrix(e.src.shape_yx, e.flip_v, e.flip_h)
        e.ref_lm.data = data["reference_landmarks_yx"]
        e.mov_lm.data = apply_affine(flip, data["moving_landmarks_yx"])
        if data.get("model") in LANDMARK_MODELS:
            e.model = data["model"]
            self.model_combo.setCurrentText(e.model)
        if data.get("affine_3x3_yx") is not None:
            e.coarse, e.fine, e.fine_source = None, data["affine_3x3_yx"], "loaded"
        self._apply(e)
        n = self._pairs(e)
        self._status(f"Loaded {n} landmark pairs from {Path(path).name}"
                     + (" with its affine" if data.get("affine_3x3_yx") is not None else ""))
        self._refresh_list()
        self._refresh_controls()

    # ── affine and image export ──────────────────────────────────────────

    def _record(self, e: Entry) -> dict:
        ref = self.reference
        return affine_record(e.fit(), e.src.shape_yx, flip_v=e.flip_v, flip_h=e.flip_h,
                             reference_px_um=ref.px_um, moving_px_um=e.px_um,
                             reference_file=ref.src.path, moving_file=e.src.path,
                             source=e.fine_source or ("coarse" if e.coarse is not None else None))

    def _on_save_affine(self):
        e = self.current_moving()
        if e is None:
            return
        if e.fit() is None and not self._confirm(
                f"{e.name} is not registered yet; save the identity (flips only)?"):
            return
        default = f"{Path(e.name).stem}_to_{Path(self.reference.name).stem}_affine.json"
        path = self._ask_path(True, "Save affine", default, "JSON (*.json)")
        if not path:
            return
        if not path.endswith(".json"):
            path += ".json"
        csv = save_affine(path, self._record(e))
        self._status(f"Saved {Path(path).name} and {csv.name}")

    def _on_export(self):
        moving = [x for x in self.entries if x is not self.reference]
        if not moving:
            return
        e = self.current_moving()
        targets = [e] if e is not None else moving
        if len(moving) > 1:
            box = QMessageBox(self)
            box.setWindowTitle("Export registered images")
            box.setText("Export which images into the reference frame?")
            this_btn = box.addButton("Selected image", QMessageBox.ButtonRole.AcceptRole) \
                if e is not None else None
            all_btn = box.addButton("All moving images", QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            clicked = box.clickedButton()
            if clicked is all_btn:
                targets = moving
            elif this_btn is None or clicked is not this_btn:
                return
        if len(targets) == 1:
            t = targets[0]
            path = self._ask_path(True, "Export registered image",
                                  f"{Path(t.name).stem.replace('.ome', '')}_registered.ome.tif",
                                  "OME-TIFF (*.ome.tif)")
            if not path:
                return
            jobs = [(t, path)]
        else:
            folder = QFileDialog.getExistingDirectory(self, "Export into folder", self._last_dir)
            if not folder:
                return
            jobs = [(t, str(Path(folder) / f"{Path(t.name).stem.replace('.ome', '')}"
                                           "_registered.ome.tif")) for t in targets]
        ref = self.reference
        work = [(t.src, t.world_affine(), p, t.name) for t, p in jobs]

        def run():
            for i, (src, affine, path, name) in enumerate(work):
                last = [-1]

                def progress(done, total, name=name, i=i):
                    pct = int(100 * done / max(total, 1))
                    if pct != last[0]:
                        last[0] = pct
                        self._status(f"Exporting {name} ({i + 1}/{len(work)}): {pct}%")

                export_registered(path, src, affine, ref.src.shape_yx,
                                  reference_px_um=ref.px_um, progress=progress)
            return [p for _, _, p, _ in work]

        self._run("Export", run,
                  lambda paths: self._status("Exported " + ", ".join(Path(p).name for p in paths)))

    # ── session ──────────────────────────────────────────────────────────

    def _on_save_session(self):
        if not self.entries:
            return
        path = self._ask_path(True, "Save session", "imgreg_session.json", "JSON (*.json)")
        if not path:
            return
        images = []
        for e in self.entries:
            images.append({
                "path": e.src.path, "scene": e.src.scene, "modality": e.modality,
                "channel": e.channel, "pixel_size_um": e.px_um,
                "flip_v": e.flip_v, "flip_h": e.flip_h,
                "coarse": e.coarse, "fine": e.fine, "fine_source": e.fine_source,
                "model": e.model, "opacity": e.opacity, "stains": e.stains,
                # As clicked: moving landmarks in unflipped layer coordinates.
                "reference_landmarks_yx": (np.asarray(e.ref_lm.data) if e.ref_lm is not None
                                           else None),
                "moving_landmarks_yx": (np.asarray(e.mov_lm.data) if e.mov_lm is not None
                                        else None),
            })
        grid = {"tile_um": self.tile_spin.value(), "tissue_only": self.tissue_only.isChecked(),
                "analysis_um": self.analysis_spin.value(), "shown": self.grid is not None}
        save_session(path, self.ref_index, images, grid=grid)
        self._status(f"Session saved to {Path(path).name}")

    def _on_load_session(self):
        path = self._ask_path(False, "Load session", "", "JSON (*.json);;All files (*)")
        if path:
            self.load_session_file(path)

    def load_session_file(self, path):
        try:
            data = load_session(path)
        except Exception as exc:
            self._status(f"Could not load session: {exc}")
            return
        if self.entries and not self._confirm("Close the current images and load the session?"):
            return
        self._clear_grid()
        for e in list(self.entries):
            self._remove_layers(e)
            e.src.close()
        self.entries.clear()
        images = data["images"]
        grid = data.get("grid") or {}
        if grid.get("tile_um"):
            self.tile_spin.setValue(float(grid["tile_um"]))
        if grid.get("analysis_um") is not None:
            self.analysis_spin.setValue(float(grid["analysis_um"]))
        if grid.get("tissue_only") is not None:
            self.tissue_only.setChecked(bool(grid["tissue_only"]))
        ref = data["reference"]
        order = [ref] + [i for i in range(len(images)) if i != ref]
        missing = [images[i]["path"] for i in order if not Path(images[i]["path"]).exists()]
        if images[ref]["path"] in missing:
            QMessageBox.warning(self, "Session", f"Reference image not found:\n{images[ref]['path']}")
            return

        @thread_worker
        def work():
            out = []
            for i in order:
                rec = images[i]
                if rec["path"] in missing:
                    continue
                try:
                    out.append((rec, open_image(rec["path"], scene=rec.get("scene", 0))))
                except Exception as exc:
                    out.append((rec, exc))
            return out

        def done(results):
            self._set_busy(False)
            errors = [f"{Path(p).name}: not found" for p in missing]
            for rec, src in results:
                if isinstance(src, Exception):
                    errors.append(f"{Path(rec['path']).name}: {src}")
                    continue
                e = self._add_entry(src)
                self._restore_entry(e, rec)
            if errors:
                QMessageBox.warning(self, "Session", "Some images were skipped:\n"
                                    + "\n".join(errors))
            self._refresh_list()
            self.image_list.setCurrentRow(0)
            self._on_selection_changed(0)
            self._status(f"Session loaded from {Path(path).name}")
            if grid.get("shown") and self.reference is not None and self.reference.px_um:
                self._on_create_grid()

        self._set_busy(True)
        self._status("Opening session images…")
        worker = work()
        worker.returned.connect(done)
        worker.errored.connect(lambda exc: (self._set_busy(False),
                                            self._status(f"Session load failed: {exc}")))
        worker.start()

    def _restore_entry(self, e: Entry, rec: dict):
        if rec.get("modality") in MODALITIES:
            e.modality = rec["modality"]
        if rec.get("channel") is not None:
            e.channel = int(rec["channel"])
        if rec.get("pixel_size_um"):
            e.px_um = float(rec["pixel_size_um"])
        e.flip_v, e.flip_h = bool(rec.get("flip_v")), bool(rec.get("flip_h"))
        e.coarse, e.fine = rec.get("coarse"), rec.get("fine")
        e.fine_source = rec.get("fine_source")
        e.model = rec.get("model") or e.model
        if isinstance(rec.get("stains"), list):
            e.stains = [str(s) for s in rec["stains"]]
        if rec.get("opacity") is not None:
            e.opacity = float(rec["opacity"])
            for layer in e.layers:
                layer.opacity = e.opacity
        if e is not self.reference:
            self._ensure_landmark_layers(e)
            if len(rec.get("reference_landmarks_yx", [])):
                e.ref_lm.data = rec["reference_landmarks_yx"]
            if len(rec.get("moving_landmarks_yx", [])):
                e.mov_lm.data = rec["moving_landmarks_yx"]
        self._apply(e)


class _blocked:
    """Context manager: block a Qt widget's signals."""

    def __init__(self, widget):
        self.widget = widget

    def __enter__(self):
        self._prev = self.widget.blockSignals(True)

    def __exit__(self, *exc):
        self.widget.blockSignals(self._prev)
