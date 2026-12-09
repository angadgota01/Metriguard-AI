"""Deployment dependency guards.

These tests encode a production failure that reached the deployed app:
``ImportError: libGL.so.1: cannot open shared object file``.

Cause: ``rapidocr`` declares a hard dependency on ``opencv_python`` (the full
GUI build). Listing ``opencv-python-headless`` in requirements.txt as well meant
pip installed *both*, and the two distributions write to the same ``cv2/``
directory - so which one actually loaded depended on install order. When the
full build won, ``import cv2`` failed on Streamlit Cloud's slim container, which
has no ``libGL.so.1``.

Fix: pin exactly one OpenCV distribution, and ship its system libraries in
``packages.txt``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"
PACKAGES = ROOT / "packages.txt"


def _pinned() -> dict[str, str]:
    """Parse requirements.txt into {normalised_name: version}."""
    out: dict[str, str] = {}
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "==" not in line:
            continue
        name, _, version = line.partition("==")
        name = name.split("[", 1)[0]  # drop extras, e.g. uvicorn[standard]
        out[name.strip().lower().replace("_", "-")] = version.strip()
    return out


def test_exactly_one_opencv_distribution_is_pinned():
    """Two OpenCV dists fight over the same cv2/ directory - never pin both."""
    pinned = _pinned()
    opencv = [n for n in pinned if n.startswith("opencv")]

    assert len(opencv) == 1, (
        f"requirements.txt pins {len(opencv)} OpenCV distributions ({opencv}). "
        "opencv-python and opencv-python-headless both install to cv2/, so the "
        "one that loads depends on install order. Pin exactly one."
    )


def test_exactly_one_opencv_distribution_is_installed():
    """Guard the live environment, not just the manifest."""
    import importlib.metadata as md

    installed = [
        d.metadata["Name"].lower()
        for d in md.distributions()
        if (d.metadata["Name"] or "").lower().startswith("opencv")
    ]
    assert len(installed) == 1, (
        f"{len(installed)} OpenCV distributions installed: {installed}. "
        "Run: pip uninstall -y opencv-python opencv-python-headless, "
        "then pip install -r requirements.txt"
    )


def test_cv2_imports():
    """The actual failure mode, asserted directly."""
    import cv2

    assert cv2.__version__


def test_packages_txt_supplies_opencv_system_libraries():
    """The full OpenCV build needs libGL and glib, absent on slim containers."""
    assert PACKAGES.exists(), (
        "packages.txt is required: the pinned OpenCV build links libGL.so.1, "
        "which Streamlit Community Cloud's base image does not provide."
    )
    listed = {
        line.strip().lower()
        for line in PACKAGES.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert "libgl1" in listed, "packages.txt must install libgl1 (provides libGL.so.1)"
    assert "libglib2.0-0" in listed, (
        "packages.txt must install libglib2.0-0 (provides libgthread-2.0.so.0)"
    )


def test_packages_txt_has_one_package_per_line():
    """apt reads this file line by line; a space-separated line silently fails."""
    for line in PACKAGES.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        assert " " not in line, (
            f"packages.txt line {line!r} contains a space. Streamlit installs one "
            "apt package per line."
        )


def test_no_heavy_ml_frameworks_are_pinned():
    """torch/paddle would blow the Community Cloud resource budget."""
    pinned = _pinned()
    for banned in ("torch", "torchvision", "paddlepaddle", "paddleocr", "tensorflow"):
        assert banned not in pinned, (
            f"{banned} is pinned. The OCR stack is deliberately ONNX-based to stay "
            "within Streamlit Community Cloud's ~1 GB budget."
        )


def test_every_pinned_requirement_is_installed_at_that_version():
    """Catches drift between the manifest and the environment tests actually run."""
    import importlib.metadata as md

    mismatches = []
    for name, version in _pinned().items():
        try:
            actual = md.version(name)
        except md.PackageNotFoundError:
            mismatches.append(f"{name}: pinned {version}, NOT INSTALLED")
            continue
        if actual != version:
            mismatches.append(f"{name}: pinned {version}, installed {actual}")

    assert not mismatches, "requirements.txt does not match the environment:\n" + "\n".join(
        mismatches
    )


@pytest.mark.parametrize(
    "module",
    [
        "fastapi", "uvicorn", "python_multipart", "itsdangerous", "cv2", "PIL", "numpy",
        "sklearn", "joblib", "pandas", "reportlab", "docx", "sqlalchemy", "bcrypt", "dotenv",
    ],
)
def test_runtime_dependency_imports(module):
    """Every module the app imports at runtime must actually import.

    RapidOCR / onnxruntime are optional extras (requirements-extras.txt) since
    the default OCR engine is the custom-trained model, so they are not listed.
    """
    __import__(module)
