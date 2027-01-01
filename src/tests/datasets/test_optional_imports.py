"""Tests that dataset imports do not require visualization extras."""

import subprocess
import sys


def test_should_import_dataset_loaders_without_importing_matplotlib():
    script = """
import sys
from shackett_utils.datasets import load_forny, load_correia, load_kopajtich
assert "matplotlib" not in sys.modules
assert "matplotlib.pyplot" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
