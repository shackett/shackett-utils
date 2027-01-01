"""Tests for dataset and causal-gene contract validators."""

import re

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from shackett_utils.datasets import validate_causal_gene_contract, validate_dataset
from shackett_utils.datasets.validate import ensure_required_files


def _loader_adata():
    obs = pd.DataFrame(index=["P1", "C1"])
    var = pd.DataFrame(index=pd.Index(["P12345", "Q67890"], name="uniprot"))
    return AnnData(X=np.array([[1.0, 2.0], [3.0, np.nan]]), obs=obs, var=var)


def _truth_adata():
    adata = _loader_adata()
    adata.obs["causal_gene"] = ["MMUT", pd.NA]
    adata.obs["truth_tier"] = ["diagnosed", "none"]
    adata.obs["is_control"] = [False, True]
    return adata


def test_should_accept_required_files_when_all_paths_exist(tmp_path):
    required_files = {
        "table.tsv": {"url": "https://example.org/table.tsv"},
    }
    (tmp_path / "table.tsv").write_text("ok\n")

    ensure_required_files(str(tmp_path), required_files)


def test_should_raise_with_source_url_when_required_files_are_missing(tmp_path):
    required_files = {
        "table.tsv": {"url": "https://example.org/table.tsv"},
    }

    with pytest.raises(
        FileNotFoundError,
        match=re.escape("https://example.org/table.tsv"),
    ):
        ensure_required_files(str(tmp_path), required_files)


def test_should_report_archive_member_when_extracted_file_is_missing(tmp_path):
    required_files = {
        "table.tsv": {
            "url": "https://example.org/raw_data.zip",
            "archive_member": "raw_data/table.tsv",
        },
    }

    with pytest.raises(FileNotFoundError, match="raw_data/table.tsv"):
        ensure_required_files(str(tmp_path), required_files)


def test_should_report_manual_prepare_step_when_derived_file_is_missing(tmp_path):
    required_files = {
        "table.csv": {
            "url": "https://example.org/table.pdf",
            "prepare": "Extract Supplementary Table 1 from the PDF to table.csv",
        },
    }

    with pytest.raises(
        FileNotFoundError,
        match="Extract Supplementary Table 1 from the PDF to table.csv",
    ):
        ensure_required_files(str(tmp_path), required_files)


def test_should_download_and_extract_missing_archive_members(
    tmp_path,
    monkeypatch,
):
    archive_path = tmp_path / "raw_data.zip"
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "table.tsv").write_text("ok\n")
    import zipfile

    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.write(source_dir / "table.tsv", arcname="raw_data/table.tsv")

    def _fake_download(url, path, timeout=30, max_retries=3):
        path_obj = tmp_path / "downloaded.zip"
        path_obj.write_bytes(archive_path.read_bytes())
        with open(path, "wb") as dest:
            dest.write(path_obj.read_bytes())

    monkeypatch.setattr(
        "shackett_utils.datasets.validate.download_url",
        _fake_download,
    )
    data_dir = tmp_path / "input"
    required_files = {
        "table.tsv": {
            "url": "https://example.org/raw_data.zip",
            "archive_member": "raw_data/table.tsv",
        },
    }

    ensure_required_files(str(data_dir), required_files)

    assert (data_dir / "table.tsv").read_text() == "ok\n"


def test_should_accept_unimodal_anndata_when_loader_contract_is_met():
    validate_dataset(_loader_adata())


def test_should_accept_dataset_without_causal_gene_contract_fields():
    validate_dataset(_loader_adata())
    with pytest.raises(ValueError, match="causal-gene contract columns"):
        validate_causal_gene_contract(_loader_adata())


def test_should_accept_dataset_when_causal_gene_contract_fields_are_present():
    validate_causal_gene_contract(_truth_adata())


def test_should_raise_when_truth_tier_is_invalid():
    adata = _truth_adata()
    adata.obs.loc["P1", "truth_tier"] = "unknown"

    with pytest.raises(ValueError, match="invalid truth_tier"):
        validate_causal_gene_contract(adata)


def test_should_raise_when_var_index_is_unnamed():
    adata = _loader_adata()
    adata.var.index.name = None

    with pytest.raises(ValueError, match="native feature ontology"):
        validate_dataset(adata)


def test_should_accept_dataset_when_features_keep_native_gene_symbols():
    adata = _loader_adata()
    adata.var.index = pd.Index(["NDUFS1", "HTRA2"], name="gene_symbol")

    validate_dataset(adata)
