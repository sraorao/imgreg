"""imgreg — register two or more microscopy images in napari.

Coarse align (global search over blurred nuclear density), fine align (nuclei
matched between the two images), and manual landmarks, for TIFF, OME-TIFF, SVS
and CZI. The registration math is adapted from the PALMS viewer.
"""

__version__ = "0.1.0"
