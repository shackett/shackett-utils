"""Tests for the Forny dataset loader."""

import re
from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest

import shackett_utils
from shackett_utils.applications.constants import FORNY_SUPPLEMENTAL_DATA_FILES
from shackett_utils.datasets import (
    load_forny,
    normalize_forny,
    validate_causal_gene_contract,
    validate_dataset,
)
from shackett_utils.datasets.constants import (
    FORNY_CAUSAL_GENE_FILE,
    FORNY_EXOMIZER_FILE,
    FORNY_MOESM3_URL,
    FORNY_SUPPLEMENTAL_DATA_FILES as DATASET_FORNY_FILES,
)


N_SAMPLES = 12
SAMPLE_IDS = [f"MMA{i:03d}" for i in range(1, N_SAMPLES + 1)]


def _write_forny_excels(data_dir):
    """Write small Forny-shaped supplemental Excel files."""
    transcriptomics = pd.DataFrame(
        {
            "ensembl_gene": ["ENSG000001", "ENSG000002", "ENSG000003"],
            **{
                sample_id: [50 + i, 10 + i, 500 + i]
                for i, sample_id in enumerate(SAMPLE_IDS)
            },
        }
    )
    proteomics = pd.DataFrame(
        {
            "PG.ProteinAccessions": ["P12345", "Q67890"],
            "PG.Genes": ["GENE1", "GENE2"],
            **{
                sample_id: [10.0 + i, 20.0 + i]
                for i, sample_id in enumerate(SAMPLE_IDS)
            },
        }
    )
    phenotypes = pd.DataFrame(
        {
            "patient_id": SAMPLE_IDS,
            "case": [0, 1] * (N_SAMPLES // 2),
            "metabolite": [float(i) for i in range(N_SAMPLES)],
            "notes": ["raw"] * N_SAMPLES,
        }
    )
    phenotypes.loc[0, "metabolite"] = np.nan
    # Last two samples are controls; one case is undiagnosed.
    phenotypes.loc[N_SAMPLES - 2 :, "case"] = 0
    causal_genes = pd.DataFrame(
        {
            "sample_id": SAMPLE_IDS,
            "variant_hgnc_symbol": ["MMUT"] * (N_SAMPLES - 3)
            + [np.nan]
            + [np.nan, np.nan],
        }
    )

    moesm3_path = data_dir / DATASET_FORNY_FILES["transcriptomics"]["file"]
    moesm4_path = data_dir / DATASET_FORNY_FILES["phenotypes"]["file"]
    causal_genes.to_csv(data_dir / FORNY_CAUSAL_GENE_FILE, index=False)
    with pd.ExcelWriter(moesm3_path) as writer:
        transcriptomics.to_excel(
            writer,
            sheet_name=DATASET_FORNY_FILES["transcriptomics"]["sheet"],
            index=False,
        )
        proteomics.to_excel(
            writer,
            sheet_name=DATASET_FORNY_FILES["proteomics"]["sheet"],
            index=False,
        )
    phenotypes.to_excel(moesm4_path, index=False)
    return transcriptomics, proteomics, phenotypes


def _annotation_table():
    return pd.DataFrame(
        {
            "File Name": [f"{sample_id}_1" for sample_id in SAMPLE_IDS]
            + [f"{SAMPLE_IDS[0]}_3"],
            "Run Label": [sample_id.replace("MMA", "MMA_") for sample_id in SAMPLE_IDS]
            + [SAMPLE_IDS[0].replace("MMA", "MMA_")],
        }
    )


@pytest.fixture
def forny_data_dir(tmp_path, monkeypatch):
    _write_forny_excels(tmp_path)
    annotation = _annotation_table()

    original_read_csv = pd.read_csv

    def _fake_read_csv(path, *args, **kwargs):
        path_str = str(path)
        if path_str.endswith(FORNY_CAUSAL_GENE_FILE) or path_str.endswith(
            FORNY_EXOMIZER_FILE
        ):
            return original_read_csv(path, *args, **kwargs)
        return annotation.copy()

    monkeypatch.setattr(
        "shackett_utils.datasets.forny.pd.read_csv",
        _fake_read_csv,
    )
    return tmp_path


def test_should_load_deposited_forny_values_when_files_exist(forny_data_dir):
    mdata = load_forny(str(forny_data_dir))

    assert set(mdata.mod.keys()) == {"transcriptomics", "proteomics"}
    assert "log2" not in mdata["transcriptomics"].layers
    assert "log2_centered" not in mdata["transcriptomics"].layers
    np.testing.assert_array_equal(
        mdata["transcriptomics"][:, "ENSG000001"].X.flatten(),
        np.array([50 + i for i in range(N_SAMPLES)]),
    )
    np.testing.assert_array_equal(
        mdata["proteomics"][:, "P12345"].X.flatten(),
        np.array([10.0 + i for i in range(N_SAMPLES)]),
    )
    assert "PG.Genes" in mdata["proteomics"].var.columns
    assert pd.isna(mdata["transcriptomics"].obs.loc["MMA001", "metabolite"])
    assert mdata["proteomics"].obs.loc["MMA001", "proteomics_runorder"] == 3
    assert mdata["proteomics"].obs.loc["MMA002", "proteomics_runorder"] == 1
    validate_dataset(mdata)
    validate_causal_gene_contract(mdata)
    assert mdata["transcriptomics"].var.index.name == "ensembl_gene"
    assert mdata["proteomics"].var.index.name == "uniprot"
    assert mdata["proteomics"].obs.loc["MMA001", "causal_gene"] == "MMUT"
    assert mdata["proteomics"].obs.loc["MMA001", "truth_tier"] == "diagnosed"
    assert bool(mdata["proteomics"].obs.loc["MMA011", "is_control"])
    assert mdata["proteomics"].obs.loc["MMA011", "truth_tier"] == "none"
    assert "is_bridge" not in mdata["proteomics"].obs.columns


def test_should_raise_when_forny_files_are_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match=re.escape(FORNY_MOESM3_URL)):
        load_forny(str(tmp_path))


def test_should_warn_when_forny_exomizer_file_is_missing(forny_data_dir, caplog):
    with caplog.at_level("WARNING"):
        mdata = load_forny(str(forny_data_dir))

    assert "gene_calls" not in mdata.uns
    assert "Exomizer results were not found" in caplog.text


def test_should_load_forny_exomizer_calls_when_file_is_present(forny_data_dir):
    rankings = pd.DataFrame(
        {
            "sample_id": ["MMA001", "MMA001"],
            "pipeline": ["exomiser", "exomiser"],
            "RANK": [1, 2],
            "GENE_SYMBOL": ["MMUT", "MMUT"],
            "ENTREZ_GENE_ID": [4594, 4594],
            "MOI": ["AR", "AD"],
            "P-VALUE": [0.0001, 0.01],
            "EXOMISER_GENE_COMBINED_SCORE": [0.97, 0.12],
        }
    )
    rankings.to_csv(forny_data_dir / FORNY_EXOMIZER_FILE, index=False)

    mdata = load_forny(str(forny_data_dir))

    gene_calls = mdata.uns["gene_calls"]
    assert gene_calls["source"] == "exomizer"
    table = gene_calls["table"]
    first = table.loc[table["sample_id"] == "MMA001"].iloc[0]
    assert first["gene_symbol"] == "MMUT"
    assert first["rank"] == 1
    assert first["score"] == 0.97
    assert first["gene_id"] == "4594"
    assert list(table.columns) == [
        "sample_id",
        "gene_symbol",
        "gene_id",
        "rank",
        "score",
        "call_types",
        "pipeline",
        "moi",
        "p_value",
    ]


def test_should_keep_non_numeric_forny_entrez_id(forny_data_dir):
    rankings = pd.DataFrame(
        {
            "sample_id": ["MMA001"],
            "RANK": [1],
            "GENE_SYMBOL": ["MMUT"],
            "ENTREZ_GENE_ID": ["not-an-id"],
        }
    )
    rankings.to_csv(forny_data_dir / FORNY_EXOMIZER_FILE, index=False)

    mdata = load_forny(str(forny_data_dir))

    assert mdata.uns["gene_calls"]["table"].iloc[0]["gene_id"] == "not-an-id"


def test_should_install_packaged_forny_causal_gene_file_when_missing(
    forny_data_dir,
):
    (forny_data_dir / FORNY_CAUSAL_GENE_FILE).unlink()

    mdata = load_forny(str(forny_data_dir))

    assert (forny_data_dir / FORNY_CAUSAL_GENE_FILE).is_file()
    assert mdata["proteomics"].obs.loc["MMA001", "causal_gene"] == "MMUT"


def test_should_keep_existing_forny_etl_import_and_normalize(forny_data_dir):
    from shackett_utils.applications.forny_etl import (
        forny_etl_and_normalize as imported_etl,
    )

    mdata = imported_etl(str(forny_data_dir))

    assert "log2_centered" in mdata["transcriptomics"].layers
    assert "log2_centered" in mdata["proteomics"].layers
    assert mdata["transcriptomics"].n_vars == 2
    assert "ENSG000002" not in mdata["transcriptomics"].var_names
    assert not mdata["transcriptomics"].obs["metabolite"].isna().any()
    assert "proteomics_runorder" in mdata["proteomics"].obs.columns
    assert "transcriptomics:metabolite" in mdata.obs.columns
    assert not mdata.obs["transcriptomics:metabolite"].isna().any()
    pd.testing.assert_series_equal(
        mdata.obs["transcriptomics:metabolite"].astype(float),
        mdata["transcriptomics"].obs["metabolite"].astype(float),
        check_names=False,
    )
    assert "transcriptomics:notes" not in mdata.obs.columns
    assert "notes" not in mdata["transcriptomics"].obs.columns
    assert FORNY_SUPPLEMENTAL_DATA_FILES == DATASET_FORNY_FILES


def test_should_add_normalized_layer_without_changing_loaded_forny_values(
    forny_data_dir,
):
    mdata = load_forny(str(forny_data_dir))
    original_x = mdata["proteomics"].X.copy()

    normalize_forny(mdata)

    assert "log2_centered" in mdata["proteomics"].layers
    np.testing.assert_array_equal(mdata["proteomics"].X, original_x)
    validate_dataset(mdata)


def test_should_raise_when_causal_gene_contract_columns_are_missing(forny_data_dir):
    mdata = load_forny(str(forny_data_dir))
    mdata["proteomics"].obs = mdata["proteomics"].obs.drop(columns=["causal_gene"])

    validate_dataset(mdata)
    with pytest.raises(ValueError, match="causal-gene contract columns"):
        validate_causal_gene_contract(mdata)


def test_should_read_version_from_package_metadata():
    assert shackett_utils.__version__ == version("shackett_utils")
