"""Tests for optional dependency helpers."""

import sys

import pytest

from shackett_utils.utils.optional import (
    create_package_importer,
    import_matplotlib_pyplot,
    import_package,
    require_matplotlib,
    require_package,
)


def test_should_cache_package_importer_results():
    importer = create_package_importer("math")

    first = importer()
    second = importer()

    assert first is second
    assert first.sqrt(9) == 3


def test_should_raise_install_hint_when_optional_package_is_missing():
    with pytest.raises(ImportError, match=r"shackett-utils\[viz\]"):
        import_package("matplotlib.missing_optional_module")


def test_should_import_matplotlib_pyplot_when_viz_extra_is_available():
    plt = import_matplotlib_pyplot()

    assert hasattr(plt, "subplots")


def test_should_run_decorated_plotting_function_when_matplotlib_is_available():
    @require_matplotlib
    def _plot_ready():
        return "ok"

    assert _plot_ready() == "ok"


def test_should_raise_when_required_package_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "missing_optional_pkg", None)

    @require_package("missing_optional_pkg")
    def _needs_missing_package():
        return "unreachable"

    with pytest.raises(ImportError, match="missing_optional_pkg"):
        _needs_missing_package()
