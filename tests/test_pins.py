"""environment.yml and pyproject.toml must pin the same versions.

conda installs from environment.yml; a pip-only install resolves pyproject.toml.
If the two drift apart, the two routes install different stacks and a bug seen
by one user cannot be reproduced by the other.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: conda-forge name -> PyPI name, where they differ.
CONDA_TO_PYPI = {"pyqt6": "pyqt6", "py-opencv": "opencv-python-headless", "dask-core": "dask"}
#: Present in environment.yml, not a pip dependency.
CONDA_ONLY = {"python", "pip"}


def _conda_pins(path):
    """``{pypi_name: version}`` from the ``dependencies:`` list of a conda env file."""
    pins = {}
    in_deps = False
    for line in path.read_text().splitlines():
        code = line.split("#")[0].rstrip()
        if not code:
            continue
        if re.match(r"^\S", code):              # a top-level key starts a new section
            in_deps = code.startswith("dependencies:")
            continue
        m = re.match(r"^\s*-\s*([A-Za-z0-9_.\-]+)(?:=([^=\s]+))?", code)
        if not in_deps or not m:
            continue
        name, version = m.group(1).lower(), m.group(2)
        if name in CONDA_ONLY:
            continue
        pins[CONDA_TO_PYPI.get(name, name)] = version
    return pins


def _pyproject_pins():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    pins = {}
    for dep in deps:
        name, _, version = dep.partition("==")
        pins[name.strip().lower()] = version.strip() or None
    return pins


def test_every_dependency_is_pinned_exactly():
    for name, version in _conda_pins(ROOT / "environment.yml").items():
        assert version, f"environment.yml: {name} is not pinned"
    for name, version in _pyproject_pins().items():
        assert version, f"pyproject.toml: {name} is not pinned with =="


def test_environment_and_pyproject_agree():
    assert _conda_pins(ROOT / "environment.yml") == _pyproject_pins()


def test_the_overlays_are_pinned_too():
    for name in ("environment-linux.yml", "environment-dev.yml"):
        for dep, version in _conda_pins(ROOT / name).items():
            assert version, f"{name}: {dep} is not pinned"
