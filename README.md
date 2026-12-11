# imgreg

A small [napari](https://napari.org) tool for registering two or more microscopy
images (H&E, IHC, immunofluorescence, ...) to one reference image.

The workflow follows the H&E registration tab of the PALMS viewer:

1. **Load.** Open TIFF, OME-TIFF, SVS or CZI files (also NDPI, SCN and QPTIFF).
   Large whole-slide pyramids are read lazily. The first image becomes the
   **reference** (★), and every other image is registered to it.
2. **Flip.** Mirror a moving image vertically or horizontally if it was
   scanned face-down.
3. **Coarse Align.** A global search over scale, rotation and reflection that
   maximises the correlation of blurred nuclear density between the two images.
   It needs no landmarks, works across modalities (brightfield ↔ fluorescence),
   and reports a confidence.
4. **Fine Align (nuclei).** Detects nuclei at full resolution in both images and
   fits the similarity that puts one set on the other, starting from the coarse
   result. Sub-micron on good tissue.
5. **Manual.** Place matching landmark pairs and **Compute Registration**
   (similarity or full affine), or use **Drag to adjust** to nudge the image by
   hand. Per-landmark residuals are shown.
6. **Save.** Save landmarks and the affine (JSON, plus a 3×3 CSV in (x, y)),
   export registered images as pyramidal OME-TIFF, and save or restore the
   whole session.

## Install

Requires conda or mamba (for example [Miniforge](https://github.com/conda-forge/miniforge)).

```bash
git clone https://github.com/sraorao/imgreg.git && cd imgreg
bash scripts/install.sh          # creates the `imgreg` env; add --dev for pytest,
                                 # --name NAME for a different env name
conda activate imgreg
imgreg                           # or: imgreg reference.ome.tif moving.svs more.czi
```

Every dependency is pinned in `environment.yml` (napari 0.8.0 on PyQt6 6.8.1,
numpy, scipy, scikit-image, OpenCV headless, tifffile, imagecodecs, czifile,
zarr, dask). There is nothing else to install. On Linux the installer also
applies `environment-linux.yml` (`libglx-devel`), which prevents a Qt6 startup
abort on remote X displays.

## Using it

- **Images panel.**
  - **Add image(s)…** opens files. The first becomes the reference, and
    **Set as reference** changes that.
  - Select an image to register it. Per image you can set:
    - The **scene/series** (multi-scene CZI, multi-series TIFF).
    - The **modality** (brightfield or fluorescence), detected automatically
      from RGB vs multichannel.
    - The **nuclear channel** for fluorescence (DAPI/Hoechst is picked
      automatically when the channel names say so).
    - The **pixel size** in µm, read from the file when it declares one.
- **Pixel sizes.** Coarse Align uses them as its scale prior, and falls back to
  tissue area when they are missing. Fine Align needs the reference's pixel size,
  because its nuclear-scale constants are stated in microns.
- **Flip / Coarse / Fine.** Coarse Align may detect that the moving image is
  mirrored. It then ticks **Flip H** for you, because the reflection is carried
  as an explicit flip, never inside the matrix.
- **Landmarks.**
  1. Click **Add Reference LM** and click a feature.
  2. Click **Add Moving LM** and click the same feature on the moving image.
  3. Repeat. Pairs are numbered.
  4. With 3 or more pairs, click **Compute Registration**.
- **Drag to adjust** switches the moving image into napari's transform mode.
  Drag or rotate it, then toggle the button off to keep the result.

The status bar shows progress. The text box shows the fit summary and a
confidence for automatic fits: a match score and margin for coarse, an
enrichment over chance for fine. `LOW CONFIDENCE` means you should check the
overlay.

## Grid & stain intensity

Once the images are registered, you can compare staining tile by tile across
all of them.

1. Set **Tile size** (default 250 µm, measured in the reference image) and click
   **Create Grid**. This needs the reference image's pixel size.
   - With **Tissue tiles only** (the default), tiles with no tissue in the
     reference are dropped.
   - Measured tiles are tinted yellow. The hidden **Grid IDs** layer labels
     each tile `r<row>_c<col>`.
2. Under **Measure**, tick what to measure. Each image is a row (the reference
   is marked ★) with its stains underneath:
   - Ticking an image ticks its usual stains: Haematoxylin and Eosin for
     brightfield, every channel for fluorescence. You can also tick or untick
     stains one by one. Nothing is ticked to start with.
   - **RGB brightfield** stains: Haematoxylin, Eosin and DAB, as optical
     density from Ruifrok–Johnston colour deconvolution (skimage `rgb2hed`).
     Higher means more stain. Red, Green and Blue are also offered as raw
     values.
   - **Fluorescence / multichannel**: each channel by name, as raw pixel values.
   - Images that aren't registered yet are greyed out.
3. Click **Measure**. Only the ticked stains are measured.
   - Each moving image is resampled through its registration, so a tile covers
     the same tissue in every image.
   - Each image × stain becomes its own **`Heat map: <image> — <stain>`**
     layer (inferno colour map; empty and non-tissue tiles stay clear). The
     first is shown and the rest are hidden; use the eye icons to switch.
   - Measuring the same image × stain again replaces its layer. Delete a heat
     map like any other layer.
4. Select a heat-map layer in the layer list to see its colour bar and range
   (1st–99th percentile of the tile means) in the panel. The **Grid IDs**
   layer (hidden by default) then labels each tile with that layer's value.
5. Click **Export CSV…** to write the tile means of every heat-map layer to
   one CSV.

**Analysis resolution** (default 1 µm/px; 0 = full resolution) sets the pixel
size the tile means are computed at. It is read from the nearest pyramid
level. Optical density is computed after downsampling, so on very
heterogeneous tissue the means are slightly lower than at full resolution.
Keep the same setting across a study.

**CPUs** (default: all) sets how many worker processes measure the tiles.
- Large jobs run in separate processes. Each one opens the image files itself
  from their paths. Threads don't scale here, because dask's per-read
  scheduling holds Python's global lock.
- Small jobs (about 8 s of work or less) stay on threads, because starting the
  processes would take longer than the work.
- With hyperthreading, setting it to the number of physical cores is usually
  just as fast.
- When calling `imgreg.grid.measure_grid` from a script, put the call under
  `if __name__ == "__main__":`. Without it, the worker processes can't start,
  and it falls back to threads with a warning.

On a 16k × 16k RGB test slide on a 2 × 10-core Xeon, measuring two images at
full resolution took 35 s with the old 4 threads, and 10 s on 20 processes.

The CSV is in long format, with one row per tile × image × stain:

| Column | Meaning |
|---|---|
| `tile_id`, `row`, `col` | Tile identity (`r<row>_c<col>`) |
| `y0_px` … `x1_px` | Tile bounds in reference pixels (end-exclusive; edge tiles may be partial) |
| `y0_um` … `x1_um` | The same bounds in µm |
| `tissue_fraction` | Fraction of the tile that is tissue in the reference (1 when *Tissue tiles only* is off) |
| `image`, `stain`, `unit` | Which measurement. `unit` is `OD` or `raw` |
| `mean_intensity` | Mean over the analysis pixels of the tile covered by that image. Empty if none |
| `n_pixels` | Analysis pixels averaged |
| `coverage` | Fraction of the tile that the image covers (below 1 past a section's edge) |

Sessions save the stain choices and grid settings, and recreate the grid on
load.

## Coordinate conventions

- The napari world is the **reference image's full-resolution pixel grid**.
- Every matrix is a 3×3 homogeneous affine.
- **(y, x)** order (napari) is used in JSON unless a key says `_xy`.
- **The saved affine** (`combined_affine_yx`) maps *raw* full-resolution moving
  pixels to reference pixels:

  ```
  [y_ref, x_ref, 1]ᵀ = combined_affine_yx · [y_mov, x_mov, 1]ᵀ
  combined_affine_yx = fit_affine_yx · flip
  ```

  `fit_affine_yx` is what Coarse, Fine or landmarks estimate. It maps the
  **flipped** moving frame, and `flip` is the V/H flip matrix. Both are saved
  separately too.
- **Other affine files:**
  - `*_affine.csv` holds the same combined matrix in **(x, y)** order: 3 rows of
    3 comma-separated numbers, no header, in the style of 10x Genomics'
    `he_imagealignment.csv`. It maps moving (x, y) pixels to reference (x, y)
    pixels.
  - When both pixel sizes are known, `combined_affine_um_yx` gives the same map
    in micrometres.
- **Landmark JSON:**
  - It contains `reference_landmarks_yx` and `moving_landmarks_yx`. The moving
    points are stored in the flipped frame, so `fit_affine_yx @ moving ≈
    reference`.
  - It also records the flips, file names and model.
  - PALMS landmark files (`xenium_landmarks_yx` / `he_landmarks_yx`) load too.

## Validation on real data

The reference was the 10x Xenium human pancreas FFPE dataset: its DAPI
morphology image (34155 × 13770 px, 0.2125 µm/px) as the reference, and its
H&E (27502 × 14896 px, 0.2738 µm/px, rotated −90°) as the moving image. The
score is the mean distance between where imgreg and 10x's own
`he_imagealignment.csv` put the H&E, over a grid across the whole slide.

| Step | Time | vs 10x alignment |
|---|---|---|
| Coarse Align | 8 s | 14.2 µm mean (19.6 µm max) |
| Fine Align (nuclei) | 86 s | **0.64 µm mean** (1.15 µm max), 36.5× enrichment |

No landmarks or segmentation were used. Nuclei were detected in both images.
Given identical inputs, the coarse search reproduces the PALMS implementation
exactly. Reproduce with `scripts/smoke_real_pair.py` (see its docstring).

## Development

```bash
bash scripts/install.sh --dev
conda activate imgreg
pytest
python scripts/smoke_real_pair.py REF MOVING   # headless coarse + fine on real images
```

The registration math (`src/imgreg/registration.py`, `src/imgreg/nuclei.py`) is
adapted from PALMS (`palms.utils.registration`, `palms.utils.nuclei_registration`),
whose docstrings record how each design choice was measured.

## License

MIT
