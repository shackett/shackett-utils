"""Tests for the Kopajtich dataset loader."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shackett_utils.datasets import (
    load_kopajtich,
    normalize_kopajtich,
    validate_causal_gene_contract,
    validate_dataset,
)
from shackett_utils.datasets.constants import (
    KOPAJTICH_DATA_FILES,
    KOPAJTICH_RAW_DATA_URL,
    KOPAJTICH_RNA_PROTOCOL_FILE,
)
from shackett_utils.datasets.kopajtich import _load_kopajtich_rna_protocol


PAPER_SAMPLES = ["C01", "P01", "P02", "P03", "OM75219_1"]
BRIDGE_SAMPLES = ["PS1.1", "PS2.1", "PS1.2", "PS2.2"]
RNA_SAMPLES = ["C01", "P01", "P02", "P03", "OM75219_1"]


def _write_kopajtich_tables(data_dir):
    """Write small Kopajtich-shaped Zenodo tables."""
    annotation = pd.DataFrame(
        {
            "SAMPLE_ID": PAPER_SAMPLES
            + ["OM75219_2", "OM99999"]
            + BRIDGE_SAMPLES,
            "gender": ["female"] * 11,
            "KNOWN_MUTATION": [
                "CONTROL",
                "NDUFS1",
                "HTRA2",
                "LIG3",
                "ELAC2",
                "ELAC2",
                np.nan,
                "ELAC2",
                "ELAC2",
                "ELAC2",
                "ELAC2",
            ],
            "CATEGORY": [
                np.nan,
                "I",
                "IIa",
                "III",
                "I",
                "I",
                np.nan,
                "I",
                "I",
                "I",
                "I",
            ],
            "PROTEOMICS_BATCH": [1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2],
            "BATCH_RUN": [1] * 11,
            "INSTRUMENT": [1] * 11,
            "AFFECTED": [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "REPLICATE": [np.nan] * 11,
            "USE_FOR_PROTEOMICS_PAPER": [
                True,
                True,
                True,
                True,
                True,
                False,
                False,
                False,
                False,
                False,
                False,
            ],
            "NORMALIZATION_SAMPLE": [
                False,
                False,
                False,
                False,
                False,
                True,
                False,
                True,
                True,
                True,
                True,
            ],
            "TISSUE": ["FIBROBLAST"] * 11,
            "GROWTH_MEDIUM": ["GLU"] * 11,
            "TREATMENT": [np.nan] * 11,
            "TRANSDUCED": [False] * 11,
            "HEAT": [False] * 11,
            "KO": [False] * 11,
        }
    )
    sample_columns = (
        PAPER_SAMPLES + ["OM75219_2", "OM99999"] + BRIDGE_SAMPLES
    )
    proteomics = pd.DataFrame(
        {
            "UNIPROT_ID": [
                "P11111",
                "Q22222",
                "Q16637",
                "P33333",
                "P44444",
                "P55555",
            ],
            **{
                sample_id: [8.0, 0.0, 16.0, 30.0, 50.0, 70.0]
                if sample_id in {"C01", "PS1.1", "PS2.1"}
                else [16.0, 40.0, 16.0, 30.0, 50.0, 70.0]
                for sample_id in sample_columns
            },
        }
    )
    # Batch 1 paper samples share Q22222 zeros with the batch bridges.
    for sample_id in ["C01", "P01", "P02", "PS1.1", "PS2.1"]:
        proteomics.loc[1, sample_id] = 0.0
    transcriptomics = pd.DataFrame(
        {
            "gene_id": [
                "ENSG00000000003.14_2",
                "ENSG00000002586.19_4",
                "ENSG00000002586.19_4_PAR_Y",
            ],
            **{
                sample_id: [10 + i, 4, 4]
                for i, sample_id in enumerate(RNA_SAMPLES)
            },
        }
    )
    annotation.to_csv(
        data_dir / KOPAJTICH_DATA_FILES["annotation"], sep="\t", index=False
    )
    proteomics.to_csv(
        data_dir / KOPAJTICH_DATA_FILES["proteomics"], sep="\t", index=False
    )
    transcriptomics.to_csv(
        data_dir / KOPAJTICH_DATA_FILES["transcriptomics"],
        sep="\t",
        index=False,
    )


@pytest.fixture
def kopajtich_data_dir(tmp_path):
    _write_kopajtich_tables(tmp_path)
    return tmp_path


def test_should_load_deposited_kopajtich_values_when_files_exist(
    kopajtich_data_dir,
):
    mdata = load_kopajtich(str(kopajtich_data_dir))

    proteomics = mdata["proteomics"]
    transcriptomics = mdata["transcriptomics"]
    assert list(proteomics.obs_names) == PAPER_SAMPLES + BRIDGE_SAMPLES
    assert "OM75219_2" not in proteomics.obs_names
    assert "OM99999" not in proteomics.obs_names
    assert list(transcriptomics.obs_names) == RNA_SAMPLES
    assert "bridge_ratio" not in proteomics.layers
    np.testing.assert_array_equal(
        proteomics[:, "P11111"].X.flatten(),
        np.array([8.0, 16.0, 16.0, 16.0, 16.0, 8.0, 8.0, 16.0, 16.0]),
    )
    assert pd.isna(np.asarray(proteomics["C01", "Q22222"].X)).all()
    assert pd.isna(np.asarray(proteomics["P01", "Q22222"].X)).all()
    np.testing.assert_array_equal(
        proteomics["P03", "Q22222"].X.flatten(),
        np.array([40.0]),
    )
    assert list(proteomics.var_names) == [
        "P11111",
        "Q22222",
        "Q16637",
        "P33333",
        "P44444",
        "P55555",
    ]
    assert proteomics.var.index.name == "uniprot"
    assert list(transcriptomics.var_names) == [
        "ENSG00000000003",
        "ENSG00000002586",
    ]
    assert transcriptomics.var.index.name == "ensembl_gene"
    np.testing.assert_array_equal(
        transcriptomics[:, "ENSG00000000003"].X.flatten(),
        np.array([10, 11, 12, 13, 14]),
    )
    validate_dataset(mdata)
    validate_causal_gene_contract(mdata)
    assert proteomics.obs.loc["P01", "causal_gene"] == "NDUFS1"
    assert proteomics.obs.loc["P01", "truth_tier"] == "diagnosed"
    assert proteomics.obs.loc["P02", "truth_tier"] == "vus"
    assert proteomics.obs.loc["P03", "truth_tier"] == "omics_derived"
    assert bool(proteomics.obs.loc["C01", "is_control"])
    assert proteomics.obs.loc["C01", "truth_tier"] == "none"
    assert pd.isna(proteomics.obs.loc["C01", "causal_gene"])
    assert bool(proteomics.obs.loc["PS1.1", "is_bridge"])
    assert pd.isna(proteomics.obs.loc["PS1.1", "causal_gene"])
    assert list(proteomics.obs.loc[PAPER_SAMPLES, "tmt_batch"]) == [1, 1, 1, 2, 2]
    assert "strand_specific" in transcriptomics.obs.columns
    assert "drop_rna_id" in transcriptomics.obs.columns
    assert transcriptomics.obs.loc[["C01", "P01", "P02", "P03"], "strand_specific"].isna().all()
    assert not bool(transcriptomics.obs.loc["OM75219_1", "strand_specific"])
    assert transcriptomics.obs.loc["OM75219_1", "drop_rna_id"] == "R0053"
    assert pd.isna(proteomics.obs.loc["PS1.1", "strand_specific"])


def test_should_load_recovered_rna_protocol_for_deposited_samples():
    protocol = _load_kopajtich_rna_protocol()

    assert len(protocol) == 146
    assert protocol.index.is_unique
    assert protocol["drop_rna_id"].is_unique
    assert int((~protocol["strand_specific"]).sum()) == 18
    assert not bool(protocol.loc["OM06865", "strand_specific"])
    assert protocol.loc["OM06865", "drop_rna_id"] == "R58657"
    assert bool(protocol.loc["OM56505", "strand_specific"])
    assert (
        Path(__file__).parents[2]
        / "shackett_utils"
        / "datasets"
        / "data"
        / KOPAJTICH_RNA_PROTOCOL_FILE
    ).is_file()


def test_should_raise_when_kopajtich_files_are_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match=re.escape(KOPAJTICH_RAW_DATA_URL)):
        load_kopajtich(str(tmp_path))
    with pytest.raises(
        FileNotFoundError,
        match="raw_data/proteomics_annotation.tsv",
    ):
        load_kopajtich(str(tmp_path))


def test_should_add_bridge_ratio_layer_and_drop_bridges_without_changing_loaded_values(
    kopajtich_data_dir,
):
    mdata = load_kopajtich(str(kopajtich_data_dir))
    original_x = mdata["proteomics"].X.copy()
    original_rna = mdata["transcriptomics"].X.copy()

    normalize_kopajtich(mdata)

    proteomics = mdata["proteomics"]
    assert "bridge_ratio" in proteomics.layers
    assert list(proteomics.obs_names) == PAPER_SAMPLES
    assert "is_bridge" not in proteomics.obs.columns
    assert "is_bridge" not in mdata["transcriptomics"].obs.columns
    np.testing.assert_array_equal(proteomics.X, original_x[:5])
    np.testing.assert_array_equal(mdata["transcriptomics"].X, original_rna)
    # Loading medians match within each synthetic batch, so the bridge ratio
    # is the log2 fold-change against the batch bridge mean.
    np.testing.assert_allclose(
        proteomics["C01", "P11111"].layers["bridge_ratio"].flatten(),
        np.array([0.0]),
    )
    np.testing.assert_allclose(
        proteomics["P01", "P11111"].layers["bridge_ratio"].flatten(),
        np.array([1.0]),
    )
    assert pd.isna(proteomics["C01", "Q22222"].layers["bridge_ratio"]).all()
    assert "log2_normalized" in mdata["transcriptomics"].layers
    validate_dataset(mdata)
    validate_causal_gene_contract(mdata)
