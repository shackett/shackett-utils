"""
Utilities for handling optional dependencies.

This module provides lazy loading for optional dependencies so package
modules can be imported even when extras such as visualization are not
installed.

Function Factories
------------------
create_package_importer:
    Create a cached package importer function.
import_package:
    Import a package, raising an informative error if it is missing.
require_package:
    Decorator to ensure a package is available before calling a function.

Convenience Functions
---------------------
import_matplotlib:
    Import and return matplotlib, raising an informative error if missing.
import_matplotlib_pyplot:
    Import and return matplotlib.pyplot, raising an informative error if missing.
import_seaborn:
    Import and return seaborn, raising an informative error if missing.

Decorators
----------
require_matplotlib:
    Decorator ensuring matplotlib is available before calling a plotting function.
require_seaborn:
    Decorator ensuring seaborn is available before calling a function.
"""

from __future__ import annotations

import importlib
from functools import lru_cache, wraps
from typing import Any, Callable, TypeVar

_F = TypeVar("_F", bound=Callable[..., Any])

PACKAGE_TO_EXTRA: dict[str, str] = {
    "matplotlib": "viz",
    "seaborn": "viz",
    "anndata": "datasets",
    "mudata": "datasets",
    "scanpy": "genomics",
    "statsmodels": "statistics",
}


def create_package_importer(package_name: str) -> Callable[[], Any]:
    """
    Create a cached package importer function.

    Parameters
    ----------
    package_name : str
        Name of the package to create an importer for.

    Returns
    -------
    Callable
        A cached function that returns the imported package.
    """

    @lru_cache(maxsize=1)
    def _import_package() -> Any:
        return import_package(package_name)

    return _import_package


def import_package(package_name: str) -> Any:
    """
    Import a package, raising an informative error if it is missing.

    Parameters
    ----------
    package_name : str
        Name of the package to import.

    Returns
    -------
    Any
        The imported package module.

    Raises
    ------
    ImportError
        If the package cannot be imported.
    """
    try:
        return importlib.import_module(package_name)
    except ImportError as exc:
        extra = _extra_for_package(package_name)
        if extra is not None:
            raise ImportError(
                f"Package {package_name} is required. "
                f"Install with: pip install shackett-utils[{extra}]"
            ) from exc
        raise ImportError(
            f"Package {package_name} is not available"
        ) from exc


def require_package(package_name: str) -> Callable[[_F], _F]:
    """
    Decorator to ensure a package is available before calling a function.

    Parameters
    ----------
    package_name : str
        Name of the package that must be available.

    Returns
    -------
    Callable
        A decorator function.
    """

    def decorator(func: _F) -> _F:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            import_package(package_name)
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


def _extra_for_package(package_name: str) -> str | None:
    if package_name in PACKAGE_TO_EXTRA:
        return PACKAGE_TO_EXTRA[package_name]
    top_level = package_name.split(".", maxsplit=1)[0]
    return PACKAGE_TO_EXTRA.get(top_level)


import_matplotlib = create_package_importer("matplotlib")
import_matplotlib_pyplot = create_package_importer("matplotlib.pyplot")
import_seaborn = create_package_importer("seaborn")

require_matplotlib = require_package("matplotlib")
require_seaborn = require_package("seaborn")
