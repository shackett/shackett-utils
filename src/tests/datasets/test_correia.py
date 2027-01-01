"""Tests for the Correia dataset loader."""

import re

import numpy as np
import pandas as pd
import pytest

from shackett_utils.datasets import (
    load_correia,
    normalize_correia,
    validate_causal_gene_contract,
    validate_dataset,
)
from shackett_utils.datasets.constants import (
    CORREIA_SDD1_URL,
    CORREIA_SUPPLEMENTAL_DATA_FILES,
)


def _write_correia_excels(data_dir):
    """Write small Correia-shaped supplemental Excel files."""
    patients = pd.DataFrame(
        {
            "Batch": [1, 1, 1, 3, 3, 1],
            "Group": [
                "Control",
                "CI",
                "MtProt (VUS)",
                "CI",
                "CI",
                "MtARS",
            ],
            "Sample": ["C01", "P01", "P07 ", "P64*", "P70*", "P30*"],
            "Gene": ["Control", "NDUFS1", "HTRA2 (VUS)", "NDUFA9", "NDUFA9", "NARS2"],
            "Notes": [
                np.nan,
                np.nan,
                "Reported mutation in HTRA2 as VUS.",
                "*P64 and P70 are samples from the same individual.",
                "*P64 and P70 are samples from the same individual.",
                "*P30 and P50 are samples from the same individual.",
            ],
        }
    )
    proteomics = pd.DataFrame(
        {
            "Protein Name": ["P12345", "GENE2"],
            "C01": [10.0, np.nan],
            "P01": [11.0, 21.0],
            "P07 (VUS)": [12.0, 22.0],
            "P70": [13.0, 23.0],
            "Majority protein IDs": ["P12345;Q99999", "Q67890;Q11111"],
            "Gene names": ["GENE1", "GENE2"],
        }
    )

    patients_path = data_dir / CORREIA_SUPPLEMENTAL_DATA_FILES["patients"]["file"]
    proteomics_path = data_dir / CORREIA_SUPPLEMENTAL_DATA_FILES["proteomics"]["file"]
    with pd.ExcelWriter(patients_path) as writer:
        patients.to_excel(
            writer,
            sheet_name=CORREIA_SUPPLEMENTAL_DATA_FILES["patients"]["sheet"],
            index=False,
            startrow=1,
        )
        writer.sheets[
            CORREIA_SUPPLEMENTAL_DATA_FILES["patients"]["sheet"]
        ].cell(1, 1, "Supplemental Data File 1: List of Patients and Controls")
    with pd.ExcelWriter(proteomics_path) as writer:
        proteomics.to_excel(
            writer,
            sheet_name=CORREIA_SUPPLEMENTAL_DATA_FILES["proteomics"]["sheet"],
            index=False,
            startrow=1,
        )
        writer.sheets[
            CORREIA_SUPPLEMENTAL_DATA_FILES["proteomics"]["sheet"]
        ].cell(
            1,
            1,
            "Supplemental Data File 2: Log2 Label-Free Quantification Intensities.",
        )


@pytest.fixture
def correia_data_dir(tmp_path):
    _write_correia_excels(tmp_path)
    return tmp_path


def test_should_load_deposited_correia_values_when_files_exist(correia_data_dir):
    adata = load_correia(str(correia_data_dir))

    assert adata.n_obs == 4
    assert list(adata.obs_names) == ["C01", "P01", "P07", "P70"]
    assert "P64" not in adata.obs_names
    assert "P30" not in adata.obs_names
    assert "median_centered" not in adata.layers
    np.testing.assert_array_equal(
        adata[:, "P12345;Q99999"].X.flatten(),
        np.array([10.0, 11.0, 12.0, 13.0]),
    )
    assert pd.isna(np.asarray(adata["C01", "Q67890;Q11111"].X)).all()
    assert list(adata.var_names) == ["P12345;Q99999", "Q67890;Q11111"]
    assert adata.var.index.name == "uniprot"
    validate_dataset(adata)
    validate_causal_gene_contract(adata)
    assert adata.obs.loc["P01", "causal_gene"] == "NDUFS1"
    assert adata.obs.loc["P01", "truth_tier"] == "diagnosed"
    assert adata.obs.loc["P07", "causal_gene"] == "HTRA2"
    assert adata.obs.loc["P07", "truth_tier"] == "vus"
    assert bool(adata.obs.loc["C01", "is_control"])
    assert adata.obs.loc["C01", "truth_tier"] == "none"
    assert pd.isna(adata.obs.loc["C01", "causal_gene"])
    assert adata.obs.loc["P70", "causal_gene"] == "NDUFA9"
    assert list(adata.obs["technical_batch"]) == [1, 1, 1, 3]
    assert list(adata.obs["disease_group"]) == [
        "Control",
        "CI",
        "MtProt (VUS)",
        "CI",
    ]
    assert list(adata.obs["Batch"]) == list(adata.obs["technical_batch"])
    assert list(adata.obs["Group"]) == list(adata.obs["disease_group"])


def test_should_raise_when_correia_files_are_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match=re.escape(CORREIA_SDD1_URL)):
        load_correia(str(tmp_path))


def test_should_add_sample_median_centered_layer_without_changing_loaded_values(
    correia_data_dir,
):
    adata = load_correia(str(correia_data_dir))
    original_x = adata.X.copy()

    normalize_correia(adata)

    assert "median_centered" in adata.layers
    np.testing.assert_array_equal(adata.X, original_x)
    np.testing.assert_allclose(
        adata["P01"].layers["median_centered"].flatten(),
        np.array([-5.0, 5.0]),
    )
    assert pd.isna(adata["C01"].layers["median_centered"]).any()
    validate_dataset(adata)
