#!/usr/bin/env python
"""Headless coarse + fine registration of a real image pair, optionally scored.

Runs exactly what the GUI's Coarse Align and Fine Align buttons run, on two
image files, and prints the fit summaries and timings. With ``--truth`` it also
reports how far the result is from an independent transform, in microns over a
grid across the whole moving image. That is an external number, unlike the
fits' own residuals.

``--truth`` takes a 3x3 CSV in (x, y) mapping moving pixels to reference pixels,
which is the format of 10x Genomics' ``<sample>_he_imagealignment.csv`` (H&E
pixels -> Xenium morphology pixels) and of imgreg's own ``*_affine.csv``.

Example (the Xenium pancreas reference, H&E onto the DAPI morphology image):

    python scripts/smoke_real_pair.py \
        outs/morphology_focus/ch0000_dapi.ome.tif \
        Xenium_V1_human_Pancreas_FFPE_he_image.ome.tif \
        --truth Xenium_V1_human_Pancreas_FFPE_he_imagealignment.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from imgreg.export import affine_record, combined_affine, save_affine  # noqa: E402
from imgreg.io import open_image  # noqa: E402
from imgreg.nuclei import fine_align  # noqa: E402
from imgreg.registration import (  # noqa: E402
    apply_affine, coarse_align, coarse_inputs, decompose, to_xy,
)


def disagreement_um(a_yx, b_yx, shape_yx, px_um, grid=50):
    h, w = shape_yx
    gy, gx = np.meshgrid(np.linspace(0, h, grid), np.linspace(0, w, grid), indexing="ij")
    pts = np.column_stack([gy.ravel(), gx.ravel()])
    d = np.linalg.norm(apply_affine(a_yx, pts) - apply_affine(b_yx, pts), axis=1) * px_um
    return {"mean": d.mean(), "median": float(np.median(d)), "p95": np.percentile(d, 95),
            "max": d.max()}


def report(label, combined, truth, shape, px):
    d = decompose(combined)
    line = f"{label}: scale {d['scale']:.5f}, rotation {d['rotation_deg']:.3f} deg"
    if truth is not None:
        t = decompose(truth)
        dis = disagreement_um(combined, truth, shape, px)
        line += (f"\n    vs truth (scale {t['scale']:.5f}, rotation {t['rotation_deg']:.3f} deg): "
                 f"mean {dis['mean']:.2f} um, median {dis['median']:.2f}, "
                 f"p95 {dis['p95']:.2f}, max {dis['max']:.2f}")
    print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("moving")
    ap.add_argument("--ref-channel", type=int, help="nuclear channel of the reference")
    ap.add_argument("--mov-channel", type=int, help="nuclear channel of the moving image")
    ap.add_argument("--ref-modality", choices=("brightfield", "fluorescence"))
    ap.add_argument("--mov-modality", choices=("brightfield", "fluorescence"))
    ap.add_argument("--ref-px", type=float, help="override reference um/px")
    ap.add_argument("--mov-px", type=float, help="override moving um/px")
    ap.add_argument("--flip-v", action="store_true")
    ap.add_argument("--flip-h", action="store_true")
    ap.add_argument("--truth", type=Path, help="3x3 (x, y) CSV, moving px -> reference px")
    ap.add_argument("--no-fine", action="store_true", help="coarse align only")
    ap.add_argument("--dump-fields", type=Path,
                    help="save the coarse search's inputs (npz) for comparison elsewhere")
    ap.add_argument("--save-affine", type=Path,
                    help="write the final registration as affine JSON + (x, y) CSV")
    args = ap.parse_args()

    ref_src, mov_src = open_image(args.reference), open_image(args.moving)
    print("reference:", ref_src.describe())
    print("moving:   ", mov_src.describe())
    ref = ref_src.reg_image(args.ref_modality, args.ref_channel, args.ref_px)
    mov = mov_src.reg_image(args.mov_modality, args.mov_channel, args.mov_px)
    print(f"reference nuclear channel: {ref_src.channel_names[ref.channel]} ({ref.modality}); "
          f"moving: {mov_src.channel_names[mov.channel]} ({mov.modality})")
    truth = None
    if args.truth:
        truth = to_xy(np.loadtxt(args.truth, delimiter=",").reshape(3, 3))
    px = ref.pixel_size_um or 1.0
    unit_note = "" if ref.pixel_size_um else "  (reference pixel size unknown: 'um' are px)"
    print(unit_note) if unit_note else None

    if args.dump_fields:
        inputs = coarse_inputs(ref, mov, args.flip_v, args.flip_h)
        np.savez(args.dump_fields, **{k: np.asarray(v, dtype=object if v is None else None)
                                      for k, v in inputs.items()})
        print(f"coarse inputs saved to {args.dump_fields}")

    t0 = time.time()
    coarse = coarse_align(ref, mov, args.flip_v, args.flip_h)
    flip_h = args.flip_h ^ coarse.mirrored
    print(f"\n== Coarse Align ({time.time() - t0:.1f} s)\n{coarse.summary()}")
    report("coarse", combined_affine(coarse.affine_3x3_yx, mov.shape_yx, args.flip_v, flip_h),
           truth, mov.shape_yx, px)

    fit, source = coarse.affine_3x3_yx, "coarse"
    if not args.no_fine:
        t0 = time.time()
        fine = fine_align(ref, mov, coarse.affine_3x3_yx, args.flip_v, flip_h,
                          progress=lambda m: print(f"   {m}", end="\r", flush=True))
        print(f"\n== Fine Align ({time.time() - t0:.1f} s)\n{fine.summary()}")
        report("fine", combined_affine(fine.affine_3x3_yx, mov.shape_yx, args.flip_v, flip_h),
               truth, mov.shape_yx, px)
        fit, source = fine.affine_3x3_yx, "nuclei"

    if args.save_affine:
        record = affine_record(fit, mov.shape_yx, flip_v=args.flip_v, flip_h=flip_h,
                               reference_px_um=ref.pixel_size_um,
                               moving_px_um=mov.pixel_size_um, reference_file=args.reference,
                               moving_file=args.moving, source=source)
        csv = save_affine(args.save_affine, record)
        print(f"affine saved to {args.save_affine} and {csv}")


if __name__ == "__main__":
    main()
