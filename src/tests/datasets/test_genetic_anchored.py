"""Tests for the combined genetic-anchored dataset loader."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from mudata import MuData

from shackett_utils.datasets import (
    load_genetic_anchored_omics_datasets,
    validate_causal_gene_contract,
    validate_dataset,
)
from shackett_utils.datasets.constants import FORNY_CAUSAL_GENE_FILE


def _load_test_module(module_name):
    """Load a sibling dataset test module so its file writers can be reused."""
    module_path = Path(__file__).with_name(f"{module_name}.py")
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_forny_tests = _load_test_module("test_forny")
_correia_tests = _load_test_module("test_correia")
_kopajtich_tests = _load_test_module("test_kopajtich")


@pytest.fixture
def genetic_anchored_dirs(tmp_path, monkeypatch):
    forny_dir = tmp_path / "forny"
    correia_dir = tmp_path / "correia"
    kopajtich_dir = tmp_path / "kopajtich"
    forny_dir.mkdir()
    correia_dir.mkdir()
    kopajtich_dir.mkdir()

    _forny_tests._write_forny_excels(forny_dir)
    _correia_tests._write_correia_excels(correia_dir)
    _kopajtich_tests._write_kopajtich_tables(kopajtich_dir)

    annotation = _forny_tests._annotation_table()
    original_read_csv = pd.read_csv

    def _fake_read_csv(path, *args, **kwargs):
        path_str = str(path)
        if path_str.endswith(FORNY_CAUSAL_GENE_FILE) or path_str.endswith(".tsv"):
            return original_read_csv(path, *args, **kwargs)
        return annotation.copy()

    monkeypatch.setattr(
        "shackett_utils.datasets.forny.pd.read_csv",
        _fake_read_csv,
    )
    return {
        "forny": str(forny_dir),
        "correia": str(correia_dir),
        "kopajtich": str(kopajtich_dir),
    }


def test_should_load_and_normalize_all_genetic_anchored_studies(
    genetic_anchored_dirs,
):
    datasets = load_genetic_anchored_omics_datasets(genetic_anchored_dirs)

    assert set(datasets) == {"forny", "correia", "kopajtich"}
    for study_name, mdata in datasets.items():
        assert isinstance(mdata, MuData)
        validate_dataset(mdata)
        validate_causal_gene_contract(mdata)
        assert study_name

    assert set(datasets["forny"].mod) == {"transcriptomics", "proteomics"}
    assert set(datasets["correia"].mod) == {"proteomics"}
    assert set(datasets["kopajtich"].mod) == {"transcriptomics", "proteomics"}
    assert "log2_centered" in datasets["forny"]["proteomics"].layers
    assert "median_centered" in datasets["correia"]["proteomics"].layers
    assert "bridge_ratio" in datasets["kopajtich"]["proteomics"].layers
    assert "PS1.1" not in datasets["kopajtich"]["proteomics"].obs_names
    assert datasets["correia"]["proteomics"].n_obs == 4


def test_should_load_deposited_values_when_normalize_is_false(
    genetic_anchored_dirs,
):
    datasets = load_genetic_anchored_omics_datasets(
        genetic_anchored_dirs,
        normalize=False,
    )

    assert "log2_centered" not in datasets["forny"]["proteomics"].layers
    assert "median_centered" not in datasets["correia"]["proteomics"].layers
    assert "bridge_ratio" not in datasets["kopajtich"]["proteomics"].layers
    assert "PS1.1" in datasets["kopajtich"]["proteomics"].obs_names


def test_should_raise_when_study_name_is_unknown(genetic_anchored_dirs):
    with pytest.raises(ValueError, match="Unknown genetic-anchored studies"):
        load_genetic_anchored_omics_datasets(
            {"forny": genetic_anchored_dirs["forny"], "cai": "/tmp/cai"}
        )
