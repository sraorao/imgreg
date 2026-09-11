"""Command-line entry point: ``imgreg [images...] [--session FILE]``."""

from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="imgreg",
        description="Register two or more microscopy images in napari "
                    "(TIFF, OME-TIFF, SVS, CZI). The first image is the reference.")
    parser.add_argument("images", nargs="*", help="image files; the first is the reference")
    parser.add_argument("--session", help="open a saved imgreg session (.json)")
    args = parser.parse_args(argv)

    import napari

    from imgreg import __version__
    from imgreg.widget import RegistrationWidget

    viewer = napari.Viewer(title=f"imgreg {__version__}")
    widget = RegistrationWidget(viewer)
    viewer.window.add_dock_widget(widget, name="Registration", area="right")
    if args.session:
        widget.load_session_file(args.session)
    elif args.images:
        widget.add_images(args.images)
    napari.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
