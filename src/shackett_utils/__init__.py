"""
Shackett Utils Package
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("shackett_utils")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"
