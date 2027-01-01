"""Shared dataset test fixtures."""

import pytest


@pytest.fixture(autouse=True)
def disable_dataset_downloads(monkeypatch):
    """Keep unit tests from downloading study files."""

    def _blocked(*args, **kwargs):
        raise OSError("dataset downloads are disabled in unit tests")

    monkeypatch.setattr(
        "shackett_utils.datasets.validate.download_url",
        _blocked,
    )
