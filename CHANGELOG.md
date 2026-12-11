# Changelog

All notable changes to this project are documented here.

## [Unreleased]

### Added
- Grid & stain intensity (`imgreg.grid` plus a widget panel):
  - A square grid over the reference image (tile size in µm, default 250),
    optionally restricted to tiles with tissue.
  - Per-image stain choice: Haematoxylin / Eosin / DAB optical density by
    colour deconvolution, raw Red / Green / Blue, or any fluorescence channel.
  - Mean intensity per tile for the ticked images and stains, computed in the reference frame at an adjustable resolution (default
    1 µm/px).
  - Exported as a long-format CSV with tile bounds (px and µm),
    tissue_fraction, n_pixels and coverage.
  - Sessions keep the stain choices and grid settings.
- The grid panel's **Measure** list shows every image with its stains as
  checkable rows, so the images and stains are chosen in one place.
  - Ticking an image ticks its usual stains; stains can be ticked one by one.
    Nothing is ticked until you tick it.
  - Unregistered images are greyed out.
- **Measure** measures only the ticked stains, and makes one
  `Heat map: <image> — <stain>` layer per image × stain.
  - The first new layer is shown; the others are hidden.
  - Measuring the same image × stain again replaces its layer.
  - Selecting a heat-map layer shows its colour bar (1st–99th percentile) in
    the panel and puts its values on the Grid IDs labels.
  - Empty and non-tissue tiles stay transparent.
- **Export CSV…** writes the tile means of every heat-map layer to one CSV.
- The grid measurement runs on all CPUs, set by a **CPUs** control:
  - Large jobs go to a spawned process pool. Each worker reopens the image files
    from their paths, and dask runs single-threaded in each worker.
  - Small jobs stay on up to 4 threads.
  - Blocks shrink (1024 → 256 px) until every worker has several.
  - A broken pool falls back to threads with a warning.
  - Results are identical to the thread path.
  - On a 16k × 16k slide, two images at full resolution: 35 s with 4 threads,
    10 s on 20 processes.
- `nuclei.hed_od()` returns all three Ruifrok–Johnston OD planes.
  `haematoxylin_od()` now uses it.
  - It evaluates skimage's `rgb2hed` formula in float32 with OpenCV: within
    1e-5 of skimage, faster, and with no BLAS thread pool.
  - Tile sums use `np.add.reduceat` per block instead of `np.bincount`.
- `tissue_mask*()` take `outline=False` to keep every piece of tissue, not only
  the largest.
- `save_session(..., grid=...)` stores the grid settings.

### Changed
- `scripts/install.sh` takes `--name NAME` to install into a differently named
  env (and passes it to `env create`), alongside `--dev`.
- `scripts/smoke_real_pair.py` takes `--save-affine` to write the final
  registration as affine JSON + (x, y) CSV.
- Widget: minimum dock width and middle-elided file names, so long slide names
  and buttons are no longer truncated.
- Published at https://github.com/sraorao/imgreg: README clone command and
  `[project.urls]` point there.
- The real-CZI tests take their sample files from `IMGREG_TEST_CZI_MULTICHANNEL`
  and `IMGREG_TEST_CZI_SLIDE` instead of hard-coded local paths, and assert
  properties any such file has (the level read must still match czifile
  pixel for pixel).

### Fixed
- Registered-image export of channel-first (C, Y, X) images held every rendered
  tile in memory until all planes were done; it now renders plane by plane
  through the same bounded prefetch window, so memory no longer grows with
  slide size or channel count.

### Added
- Project scaffold: pinned conda environment (`environment.yml`), Linux overlay
  (`environment-linux.yml`, libglx-devel for the Qt6/GLX startup abort), dev
  overlay (`environment-dev.yml`, pytest), `pyproject.toml`, and
  `scripts/install.sh`.
- `imgreg.registration`: flips, coarse alignment (global scale/rotation/mirror
  search over blurred nuclear density), and landmark fits (similarity or full
  affine). Adapted from PALMS `palms.utils.registration` and generalised from
  H&E→Xenium to any reference/moving pair, brightfield or fluorescence.
  `coarse_inputs()` exposes exactly what the search is given.
- `imgreg.nuclei`: fine alignment from nuclei detected in *both* images
  (haematoxylin peaks for brightfield, nuclear-stain peaks for fluorescence),
  PALMS's scale/rotation bracket + annealed soft-assignment fit, and a new
  fluorescence nucleus detector. Tile detection runs on a thread pool.
- `imgreg.io`: lazy pyramids from TIFF / OME-TIFF / SVS / NDPI (tifffile) and
  CZI (czifile, level-0 ROI reads per dask block); pixel size from OME-XML, SVS
  `MPP =`, sane TIFF resolution tags or CZI scaling; channel names; synthesised
  levels for flat files; extra axes reduced to their first index.
- `imgreg.export`: landmark JSON (PALMS files load too), affine JSON + (x, y)
  CSV (10x `he_imagealignment.csv` style) + µm-space affine, session save/restore
  with relative paths, and tiled pyramidal OME-TIFF export of registered images.
- `imgreg.widget` / `imgreg.app`: napari dock widget mirroring the PALMS H&E
  tab: image list with reference, per-image scene/modality/channel/pixel size,
  flips, opacity, Coarse / Fine (nuclei) / Reset, landmarks with numbered pairs
  and residuals, Drag to adjust (napari transform mode), save/load and export.
  `imgreg [images...] [--session FILE]` launches it.
- `scripts/smoke_real_pair.py`: headless coarse + fine on a real pair, scored
  against an independent (x, y) CSV transform.
- Tests: synthetic registration/nuclei/io/export tests (ported from PALMS where
  they exist), real-CZI tests when the sample files are present, a GUI workflow
  test on a hidden napari viewer, and a pin-consistency test.

### Fixed (during development)
- CZI pyramid levels were read one pixel off: a level's grid starts at its own
  bbox origin times the nominal factor, not the level-0 origin over the measured
  size ratio.
- OpenCV is set single-threaded once at import: its 40-thread pool made the
  coarse search ~10x slower on small fields, and toggling the pool size from
  napari worker threads preceded intermittent native aborts.
