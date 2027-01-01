"""Tests for the CCLE dataset loader."""

import numpy as np
import pandas as pd
import pytest
from mudata import read_h5mu

from shackett_utils.datasets import (
    GeneCallSet,
    load_ccle,
    validate_causal_gene_contract,
    validate_dataset,
)
from shackett_utils.datasets.constants import CCLE_DATA_FILES, DEPMAP_RELEASE


def _write_ccle_tables(data_dir):
    """Write small CCLE- and DepMap-shaped tables."""
    model = pd.DataFrame(
        {
            "ModelID": ["ACH-000001", "ACH-000002", "ACH-000003", "ACH-000004"],
            "CellLineName": ["LINE1", "LINE2", "LINE3", "LINE4"],
            "CCLEName": [
                "LINE1_LUNG",
                "LINE2_BREAST",
                "LINE3_SKIN",
                "LINE4_OVARY",
            ],
            "OncotreeLineage": ["Lung", "Breast", "Skin", "Ovary/Fallopian Tube"],
            "OncotreePrimaryDisease": [
                "Lung Cancer",
                "Breast Cancer",
                "Melanoma",
                "Ovarian Cancer",
            ],
        }
    )
    expression = pd.DataFrame(
        {
            "SequencingID": ["CDS-1", "CDS-2", "CDS-3"],
            "ModelID": ["ACH-000001", "ACH-000001", "ACH-000002"],
            "ModelConditionID": ["MC-1", "MC-1", "MC-2"],
            "IsDefaultEntryForModel": ["No", "Yes", "Yes"],
            "IsDefaultEntryForMC": ["No", "Yes", "Yes"],
            "KRAS (3845)": [1.5, 4.0, 5.5],
            "TP53 (7157)": [2.0, 3.0, np.nan],
        }
    )
    proteomics = pd.DataFrame(
        {
            "Protein_Id": ["sp|P01116|RASK_HUMAN", "sp|P04637|P53_HUMAN"],
            "Gene_Symbol": ["KRAS", "TP53"],
            "Description": ["KRAS", "TP53"],
            "Group_ID": [0, 1],
            "Uniprot": ["RASK_HUMAN", "P53_HUMAN"],
            "Uniprot_Acc": ["P01116", "P04637"],
            "TenPx01_Peptides": [4, 7],
            "LINE1_LUNG_TenPx01": [0.4, np.nan],
            "LINE1_LUNG_TenPx02": [9.9, 9.9],
            "LINE3_SKIN_TenPx01": [-0.2, 1.1],
        }
    )
    metabolomics = pd.DataFrame(
        {
            "CCLE_ID": ["LINE2_BREAST", "LINE4_OVARY"],
            "DepMap_ID": ["ACH-000002", "ACH-000004"],
            "alanine": [5.1, 5.8],
            "citrate": [6.2, 6.4],
        }
    )
    damaging = pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2],
            "SequencingID": ["CDS-1", "CDS-1b", "CDS-2"],
            "ModelID": ["ACH-000001", "ACH-000001", "ACH-000002"],
            "ModelConditionID": ["MC-1", "MC-1", "MC-2"],
            "IsDefaultEntryForModel": ["Yes", "No", "Yes"],
            "IsDefaultEntryForMC": ["Yes", "No", "Yes"],
            "KRAS (3845)": [1.0, 0.0, 0.0],
            "TP53 (7157)": [0.0, 1.0, 1.0],
        }
    )
    hotspot = pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2],
            "SequencingID": ["CDS-1", "CDS-1b", "CDS-3"],
            "ModelID": ["ACH-000001", "ACH-000001", "ACH-000003"],
            "ModelConditionID": ["MC-1", "MC-1", "MC-3"],
            "IsDefaultEntryForModel": ["Yes", "No", "Yes"],
            "IsDefaultEntryForMC": ["Yes", "No", "Yes"],
            "KRAS (3845)": [1.0, 0.0, 0.0],
        }
    )

    model.to_csv(data_dir / CCLE_DATA_FILES["model"], index=False)
    expression.to_csv(data_dir / CCLE_DATA_FILES["transcriptomics"], index=False)
    proteomics.to_csv(data_dir / CCLE_DATA_FILES["proteomics"], index=False)
    metabolomics.to_csv(data_dir / CCLE_DATA_FILES["metabolomics"], index=False)
    damaging.to_csv(data_dir / CCLE_DATA_FILES["mutations_damaging"], index=False)
    hotspot.to_csv(data_dir / CCLE_DATA_FILES["mutations_hotspot"], index=False)


@pytest.fixture
def ccle_data_dir(tmp_path):
    _write_ccle_tables(tmp_path)
    return tmp_path


def test_should_load_deposited_ccle_values_when_files_exist(ccle_data_dir, capsys):
    mdata = load_ccle(str(ccle_data_dir))

    assert set(mdata.mod.keys()) == {
        "transcriptomics",
        "proteomics",
        "metabolomics",
        "mutations",
    }
    assert list(mdata["transcriptomics"].obs_names) == ["ACH-000001", "ACH-000002"]
    assert list(mdata["proteomics"].obs_names) == ["ACH-000001", "ACH-000003"]
    assert list(mdata["metabolomics"].obs_names) == ["ACH-000002", "ACH-000004"]
    assert list(mdata["mutations"].obs_names) == [
        "ACH-000001",
        "ACH-000002",
        "ACH-000003",
    ]
    assert "ACH-000004" in mdata.obs_names
    assert "ACH-000003" in mdata.obs_names

    np.testing.assert_array_equal(
        mdata["transcriptomics"][:, "KRAS (3845)"].X.flatten(),
        np.array([4.0, 5.5]),
    )
    assert pd.isna(np.asarray(mdata["transcriptomics"]["ACH-000002", "TP53 (7157)"].X)).all()
    np.testing.assert_array_equal(
        mdata["proteomics"][:, "P01116"].X.flatten(),
        np.array([0.4, -0.2]),
    )
    assert pd.isna(np.asarray(mdata["proteomics"]["ACH-000001", "P04637"].X)).all()
    np.testing.assert_array_equal(
        mdata["metabolomics"][:, "alanine"].X.flatten(),
        np.array([5.1, 5.8]),
    )

    mutations = mdata["mutations"]
    assert mutations["ACH-000001", "KRAS (3845)"].layers["damaging"].flatten()[0] == 1.0
    assert mutations["ACH-000002", "KRAS (3845)"].layers["damaging"].flatten()[0] == 0.0
    assert pd.isna(
        mutations["ACH-000003", "KRAS (3845)"].layers["damaging"]
    ).all()
    assert mutations["ACH-000003", "KRAS (3845)"].layers["hotspot"].flatten()[0] == 0.0
    assert pd.isna(
        mutations["ACH-000002", "KRAS (3845)"].layers["hotspot"]
    ).all()
    assert pd.isna(
        mutations["ACH-000001", "TP53 (7157)"].layers["hotspot"]
    ).all()

    assert mdata["transcriptomics"].obs.loc["ACH-000001", "line_id"] == "ACH-000001"
    assert mdata["transcriptomics"].obs.loc["ACH-000001", "tissue"] == "Lung"
    assert mdata["proteomics"].obs.loc["ACH-000003", "tissue"] == "Skin"
    assert mdata["transcriptomics"].var.index.name == "depmap_gene"
    assert mdata["proteomics"].var.index.name == "uniprot"
    assert mdata["metabolomics"].var.index.name == "metabolite"
    assert mdata["mutations"].var.index.name == "depmap_gene"
    assert mdata.uns["depmap_release"] == DEPMAP_RELEASE
    assert mdata.uns["metabolomics_imputed_at_source"] is True
    assert mdata["metabolomics"].uns["imputed_at_source"] is True
    assert mdata.uns["proteomics_dropped_replicates"] == ["LINE1_LUNG_TenPx02"]
    assert mdata.uns["line_counts"] == {
        "transcriptomics": 2,
        "proteomics": 2,
        "metabolomics": 2,
        "mutations": 3,
    }
    gene_calls = mdata.uns["gene_calls"]
    assert gene_calls["source"] == "depmap_mutations"
    assert gene_calls["release"] == DEPMAP_RELEASE
    assert gene_calls["sample_ids"] == ["ACH-000001", "ACH-000002", "ACH-000003"]
    table = gene_calls["table"]
    kras = table.loc[
        (table["sample_id"] == "ACH-000001") & (table["gene_symbol"] == "KRAS")
    ].iloc[0]
    assert kras["gene_id"] == "3845"
    assert kras["call_types"] == "damaging,hotspot"
    assert pd.isna(kras["rank"])
    tp53 = table.loc[
        (table["sample_id"] == "ACH-000002") & (table["gene_symbol"] == "TP53")
    ].iloc[0]
    assert tp53["call_types"] == "damaging"
    assert "ACH-000003" not in set(table["sample_id"])
    captured = capsys.readouterr()
    assert "CCLE line counts:" in captured.out
    assert "transcriptomics=2" in captured.out
    assert "mutations=3" in captured.out
    validate_dataset(mdata)
    with pytest.raises(ValueError, match="causal-gene contract columns"):
        validate_causal_gene_contract(mdata)

    restored_calls = GeneCallSet.from_uns(gene_calls)
    assert restored_calls.samples["ACH-000001"][0].gene_symbol == "KRAS"
    assert restored_calls.samples["ACH-000003"] == []

    write_path = ccle_data_dir / "ccle.h5mu"
    mdata.write(write_path)
    restored = read_h5mu(write_path)
    written_calls = restored.uns["gene_calls"]
    assert written_calls["source"] == "depmap_mutations"
    assert list(written_calls["table"]["gene_symbol"]) == list(table["gene_symbol"])


def test_should_raise_when_ccle_files_are_missing(tmp_path, monkeypatch):
    def _fail_download(url, path, timeout=30, max_retries=3):
        raise OSError(f"unexpected download: {url}")

    monkeypatch.setattr(
        "shackett_utils.datasets.validate.download_url",
        _fail_download,
    )
    with pytest.raises(FileNotFoundError, match="DepMap Public 26Q3"):
        load_ccle(str(tmp_path))


def test_should_load_gzipped_proteomics_matrix(ccle_data_dir):
    proteomics_path = ccle_data_dir / CCLE_DATA_FILES["proteomics"]
    gzip_path = ccle_data_dir / f"{CCLE_DATA_FILES['proteomics']}.gz"
    pd.read_csv(proteomics_path).to_csv(gzip_path, index=False)
    proteomics_path.unlink()

    mdata = load_ccle(str(ccle_data_dir))

    assert list(mdata["proteomics"].obs_names) == ["ACH-000001", "ACH-000003"]
    validate_dataset(mdata)
