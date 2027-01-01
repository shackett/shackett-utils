"""Tests for dataset download helpers."""

import zipfile
from pathlib import Path

from shackett_utils.datasets import (
    download_correia,
    download_forny,
    download_genetic_anchored_omics_datasets,
    download_kopajtich,
)
from shackett_utils.datasets.constants import (
    CORREIA_REQUIRED_FILES,
    DEFAULT_DATASETS_DIR,
    FORNY_CAUSAL_GENE_FILE,
    FORNY_DOWNLOAD_FILES,
    FORNY_MOESM1_PDF,
    KOPAJTICH_REQUIRED_FILES,
)
from shackett_utils.datasets.paths import resolve_datasets_dir, resolve_study_dir


def test_should_default_dataset_root_to_desktop_shackett_datasets():
    assert DEFAULT_DATASETS_DIR == Path(
        "~/Desktop/DATA/shackett_datasets"
    ).expanduser()
    assert resolve_datasets_dir() == DEFAULT_DATASETS_DIR
    assert resolve_study_dir("forny") == DEFAULT_DATASETS_DIR / "forny"


def test_should_download_forny_files_into_study_directory(tmp_path, monkeypatch):
    def _fake_download(url, path, timeout=30, max_retries=3):
        Path(path).write_bytes(b"forny")

    monkeypatch.setattr(
        "shackett_utils.datasets.validate.download_url",
        _fake_download,
    )

    study_dir = download_forny(tmp_path)

    assert study_dir == tmp_path / "forny"
    for filename in FORNY_DOWNLOAD_FILES:
        assert (study_dir / filename).is_file()
    assert (study_dir / FORNY_MOESM1_PDF).is_file()
    causal_genes = study_dir / FORNY_CAUSAL_GENE_FILE
    assert causal_genes.is_file()
    assert "variant_hgnc_symbol" in causal_genes.read_text()


def test_should_download_correia_files_into_study_directory(tmp_path, monkeypatch):
    def _fake_download(url, path, timeout=30, max_retries=3):
        Path(path).write_bytes(b"correia")

    monkeypatch.setattr(
        "shackett_utils.datasets.validate.download_url",
        _fake_download,
    )

    study_dir = download_correia(tmp_path)

    assert study_dir == tmp_path / "correia"
    for filename in CORREIA_REQUIRED_FILES:
        assert (study_dir / filename).read_bytes() == b"correia"


def test_should_extract_kopajtich_tables_into_study_directory(
    tmp_path,
    monkeypatch,
):
    archive_path = tmp_path / "raw_data.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for spec in KOPAJTICH_REQUIRED_FILES.values():
            archive.writestr(spec["archive_member"], "kopajtich\n")

    def _fake_download(url, path, timeout=30, max_retries=3):
        Path(path).write_bytes(archive_path.read_bytes())

    monkeypatch.setattr(
        "shackett_utils.datasets.validate.download_url",
        _fake_download,
    )

    study_dir = download_kopajtich(tmp_path)

    assert study_dir == tmp_path / "kopajtich"
    for filename in KOPAJTICH_REQUIRED_FILES:
        assert (study_dir / filename).read_text() == "kopajtich\n"


def test_should_download_all_genetic_anchored_studies(tmp_path, monkeypatch):
    archive_path = tmp_path / "raw_data.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for spec in KOPAJTICH_REQUIRED_FILES.values():
            archive.writestr(spec["archive_member"], "kopajtich\n")

    def _fake_download(url, path, timeout=30, max_retries=3):
        if str(url).endswith("raw_data.zip?download=1"):
            Path(path).write_bytes(archive_path.read_bytes())
            return
        Path(path).write_bytes(b"study")

    monkeypatch.setattr(
        "shackett_utils.datasets.validate.download_url",
        _fake_download,
    )

    study_dirs = download_genetic_anchored_omics_datasets(tmp_path)

    assert set(study_dirs) == {"forny", "correia", "kopajtich"}
    assert study_dirs["forny"] == tmp_path / "forny"
    assert study_dirs["correia"] == tmp_path / "correia"
    assert study_dirs["kopajtich"] == tmp_path / "kopajtich"
