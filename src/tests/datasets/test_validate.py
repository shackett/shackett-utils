"""Tests for dataset and causal-gene contract validators."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from shackett_utils.datasets import validate_causal_gene_contract, validate_dataset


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
