"""
Load the Forny et al. 2023 MMA multi-omics dataset as deposited.

Public Functions
----------------
load_forny
    Read supplemental Excel files, build MuData, and attach proteomics run order.
normalize_forny
    Add log2-centered layers without changing deposited values.
read_forny_inputs
    Read supplemental tables and proteomics run order once.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import pandas as pd
from anndata import AnnData
from mudata import MuData

import shackett_utils.genomics.adata_processing as processing
from shackett_utils.datasets.constants import (
    FORNY_CAUSAL_GENE_FILE,
    FORNY_EXOMIZER_FILE,
    FORNY_PROTEOMICS_FILE_NAMES_URL,
    FORNY_REQUIRED_FILES,
    FORNY_SUPPLEMENTAL_DATA_FILES,
)
from shackett_utils.datasets.gene_calls import GeneCall, GeneCallSet
from shackett_utils.datasets.download import install_packaged_forny_causal_genes
from shackett_utils.datasets.paths import resolve_study_dir
from shackett_utils.datasets.validate import (
    ensure_required_files,
    validate_dataset,
)

logger = logging.getLogger(__name__)


def load_forny(data_dir: Optional[Union[str, Path]] = None) -> MuData:
    """
    Load the Forny 2023 dataset with values as deposited.

    Reads the supplemental Excel files and Supplementary Table 1, builds a
    MuData object, and adds proteomics run order plus causal-gene fields to
    sample metadata. Does not impute, transform, or normalize.

    Parameters
    ----------
    data_dir : str, Path, or None, default=None
        Path to the directory containing the Forny supplemental files:
        MOESM3, MOESM4, and ``42255_2022_720_MOESM1_ESM_sup_tab1.csv``.
        ``None`` uses ``~/Desktop/DATA/shackett_datasets/forny``.
        Missing Excel files are downloaded from the original supplements.
        The causal-gene CSV is installed from the packaged table.

    Returns
    -------
    MuData
        MuData with transcriptomics and proteomics modalities and raw
        phenotypes, proteomics_runorder, causal_gene, truth_tier, and
        is_control in obs. If ``exomiser_genes_v1.csv`` is present,
        ``uns["gene_calls"]`` stores the shared ranked Exomizer call table.
    """
    data_dir = str(resolve_study_dir("forny", data_dir))
    supplemental_data, run_order = read_forny_inputs(data_dir)
    phenotypes_df = _add_forny_contract_obs(
        supplemental_data["phenotypes"],
        supplemental_data["causal_genes"],
    ).join(run_order, how="left")
    mdata = _load_forny_mudata(supplemental_data, phenotypes_df)
    mdata.uns["raw_phenotypes"] = supplemental_data["phenotypes"].copy()
    mdata.uns["proteomics_runorder"] = run_order.copy()
    _attach_forny_exomizer_calls(mdata, data_dir)
    validate_dataset(mdata)
    return mdata


def normalize_forny(mdata: MuData) -> MuData:
    """
    Add Forny log2-centered layers and leave deposited values in ``.X``.

    Parameters
    ----------
    mdata : MuData
        MuData returned by ``load_forny()``.

    Returns
    -------
    MuData
        The same object with ``log2`` and ``log2_centered`` layers added.
    """
    processing.log2_transform(mdata["transcriptomics"], pseudocount=1)
    processing.log2_transform(mdata["proteomics"], pseudocount=0)
    processing.center_rows_and_columns_mudata(
        mdata, layer="log2", new_layer_name="log2_centered"
    )
    return mdata


def read_forny_inputs(
    data_dir: str,
) -> Tuple[Dict[str, pd.DataFrame], pd.Series]:
    """
    Read Forny supplemental tables and proteomics run order.

    Parameters
    ----------
    data_dir : str
        Directory containing the supplemental Excel files and causal-gene
        table.

    Returns
    -------
    Tuple[Dict[str, pd.DataFrame], pd.Series]
        Indexed transcriptomics, proteomics, and phenotypes tables, plus
        proteomics run order keyed by patient_id.
    """
    supplemental_data = _load_supplemental_data(_get_supplemental_data_paths(data_dir))
    supplemental_data["causal_genes"] = _load_forny_causal_genes(data_dir)
    return supplemental_data, _get_proteomics_run_order()


def _attach_forny_exomizer_calls(mdata: MuData, data_dir: str) -> None:
    """
    Load optional Exomizer rankings into ``mdata.uns``.

    Parameters
    ----------
    mdata : MuData
        Loaded Forny object.
    data_dir : str
        Directory that may contain ``exomiser_genes_v1.csv``.
    """
    exomizer_path = os.path.join(data_dir, FORNY_EXOMIZER_FILE)
    if not os.path.isfile(exomizer_path):
        logger.warning(
            "Exomizer results were not found at %s; "
            "skipping uns['gene_calls'].",
            exomizer_path,
        )
        return
    mdata.uns["gene_calls"] = _load_forny_exomizer_calls(exomizer_path).to_uns()


def _load_forny_exomizer_calls(exomizer_path: str) -> GeneCallSet:
    """
    Read Exomizer gene rankings into a shared call set.

    Parameters
    ----------
    exomizer_path : str
        Path to ``exomiser_genes_v1.csv``.

    Returns
    -------
    GeneCallSet
        Ranked gene calls keyed by sample ID.
    """
    rankings = pd.read_csv(exomizer_path)
    required = {"sample_id", "GENE_SYMBOL", "RANK"}
    missing = sorted(required - set(rankings.columns))
    if missing:
        raise ValueError(
            f"{FORNY_EXOMIZER_FILE} is missing required columns: {missing}."
        )
    samples: Dict[str, list] = {}
    for row in rankings.to_dict(orient="records"):
        sample_id = str(row["sample_id"])
        entrez_id = row.get("ENTREZ_GENE_ID")
        samples.setdefault(sample_id, []).append(
            GeneCall(
                gene_symbol=str(row["GENE_SYMBOL"]),
                gene_id=_optional_entrez_id(entrez_id),
                rank=None if pd.isna(row["RANK"]) else int(row["RANK"]),
                score=_optional_float(row.get("EXOMISER_GENE_COMBINED_SCORE")),
                pipeline=_optional_str(row.get("pipeline")),
                moi=_optional_str(row.get("MOI")),
                p_value=_optional_float(row.get("P-VALUE")),
            )
        )
    return GeneCallSet(
        source="exomizer",
        release=FORNY_EXOMIZER_FILE,
        samples=samples,
    )


def _optional_float(value) -> Optional[float]:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _optional_str(value) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    return str(value)


def _optional_entrez_id(value) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return str(value)
    if as_float.is_integer():
        return str(int(as_float))
    return str(value)


def _load_forny_causal_genes(data_dir: str) -> pd.Series:
    """
    Load Forny causal gene symbols keyed by patient_id.

    Parameters
    ----------
    data_dir : str
        Directory containing the supplemental files.

    Returns
    -------
    pd.Series
        HGNC symbols indexed by patient_id. Missing diagnoses stay as NA.
    """
    causal_gene_path = os.path.join(data_dir, FORNY_CAUSAL_GENE_FILE)
    causal_genes = pd.read_csv(causal_gene_path)
    return causal_genes.set_index("sample_id")["variant_hgnc_symbol"]


def _add_forny_contract_obs(
    phenotypes_df: pd.DataFrame,
    causal_genes: pd.Series,
) -> pd.DataFrame:
    """
    Add causal-gene contract columns to Forny phenotypes.

    Parameters
    ----------
    phenotypes_df : pd.DataFrame
        Raw phenotypes indexed by patient_id.
    causal_genes : pd.Series
        Causal gene symbols indexed by patient_id.

    Returns
    -------
    pd.DataFrame
        Phenotypes with is_control, causal_gene, and truth_tier.
    """
    annotated = phenotypes_df.copy()
    annotated["is_control"] = annotated["case"] == 0
    annotated["causal_gene"] = causal_genes.reindex(annotated.index)
    annotated["truth_tier"] = "none"
    annotated.loc[annotated["causal_gene"].notna(), "truth_tier"] = "diagnosed"
    return annotated


def _get_proteomics_run_order(
    proteomics_file_names_url: str = FORNY_PROTEOMICS_FILE_NAMES_URL,
) -> pd.Series:
    """
    Parse proteomics run order from PRIDE repository file names.

    For samples with multiple runs, returns the max run order (typically the
    highest-quality rerun).

    Parameters
    ----------
    proteomics_file_names_url : str, optional
        URL or path to the tab-separated sample annotation file.

    Returns
    -------
    pd.Series
        Series mapping patient_id to proteomics_runorder (max per patient).
    """
    proteomics_file_names = pd.read_csv(proteomics_file_names_url, sep="\t")
    proteomics_file_names["proteomics_runorder"] = [
        _runorder_from_filename(fn) for fn in proteomics_file_names["File Name"]
    ]
    proteomics_file_names["patient_id"] = proteomics_file_names[
        "Run Label"
    ].str.replace("_", "")
    # some samples have multiple files in the PRIDE proteomics repository but they each sample is just a single observation in the
    # final dataset. Here we'll take the max run order for each patient. These likely reflect reruns due to technical failures
    # so the max run order sample is usually the one with the best technical quality.
    proteomics_file_names = proteomics_file_names.groupby("patient_id")[
        "proteomics_runorder"
    ].max()

    return proteomics_file_names


def _get_supplemental_data_paths(
    supplemental_data_dir: str,
) -> Dict[str, Dict[str, Any]]:
    """
    Resolve paths to supplemental data files and ensure they exist.

    Parameters
    ----------
    supplemental_data_dir : str
        Base directory containing the supplemental Excel files.

    Returns
    -------
    Dict[str, Dict[str, Any]]
        Dict mapping data type to {"path": str, "sheet": str | int}.

    Raises
    ------
    FileNotFoundError
        If any required file is missing.
    """
    install_packaged_forny_causal_genes(supplemental_data_dir)
    ensure_required_files(supplemental_data_dir, FORNY_REQUIRED_FILES)
    return {
        x: {"path": os.path.join(supplemental_data_dir, y["file"]), "sheet": y["sheet"]}
        for x, y in FORNY_SUPPLEMENTAL_DATA_FILES.items()
    }


def _load_forny_mudata(
    supplemental_data: Dict[str, pd.DataFrame],
    phenotypes_df: pd.DataFrame,
) -> MuData:
    """
    Build MuData from transcriptomics, proteomics, and phenotype DataFrames.

    Parameters
    ----------
    supplemental_data : Dict[str, pd.DataFrame]
        Dict with "transcriptomics", "proteomics", and "phenotypes" DataFrames.
    phenotypes_df : pd.DataFrame
        Phenotypes indexed by patient_id.

    Returns
    -------
    MuData
        MuData with transcriptomics and proteomics modalities.
    """
    transcr_adata = AnnData(
        X=supplemental_data["transcriptomics"].T,
        # some samples are missing
        obs=phenotypes_df.loc[
            phenotypes_df.index.isin(supplemental_data["transcriptomics"].columns)
        ],
    )
    transcr_adata.var.index.name = "ensembl_gene"

    protein_metadata_vars = supplemental_data["proteomics"].columns[
        supplemental_data["proteomics"].columns.str.startswith("PG")
    ]

    proteomics_adata = AnnData(
        # drop protein metadata vars and transpose
        X=supplemental_data["proteomics"].drop(protein_metadata_vars, axis=1).T,
        # some samples are missing
        obs=phenotypes_df.loc[
            phenotypes_df.index.isin(supplemental_data["proteomics"].columns)
        ],
        var=supplemental_data["proteomics"][protein_metadata_vars],
    )
    proteomics_adata.var.index.name = "uniprot"

    return MuData({"transcriptomics": transcr_adata, "proteomics": proteomics_adata})


def _load_supplemental_data(
    supplemental_data_paths: Dict[str, Dict[str, Any]],
) -> Dict[str, pd.DataFrame]:
    """
    Load and format supplemental Excel files into DataFrames.

    Parameters
    ----------
    supplemental_data_paths : Dict[str, Dict[str, Any]]
        Dict mapping data type to {"path": str, "sheet": str | int}.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Dict with "transcriptomics", "proteomics", and "phenotypes" DataFrames,
        each with appropriate index set.
    """
    supplemental_data = {
        x: pd.read_excel(y["path"], sheet_name=y["sheet"])
        for x, y in supplemental_data_paths.items()
    }

    # formatting
    supplemental_data["transcriptomics"] = (
        supplemental_data["transcriptomics"]
        .rename({"Unnamed: 0": "ensembl_gene"}, axis=1)
        .set_index("ensembl_gene")
    )
    supplemental_data["proteomics"] = (
        supplemental_data["proteomics"]
        .rename({"PG.ProteinAccessions": "uniprot"}, axis=1)
        .set_index("uniprot")
    )
    supplemental_data["phenotypes"] = (
        supplemental_data["phenotypes"]
        .rename({"Unnamed: 0": "patient_id"}, axis=1)
        .set_index("patient_id")
    )

    return supplemental_data


def _runorder_from_filename(fn: str) -> int:
    """
    Extract run order integer from a filename.

    Expects filename format ending in "_<runorder>" (e.g. "sample_2" -> 2).

    Parameters
    ----------
    fn : str
        Filename containing run order as the last underscore-separated segment.

    Returns
    -------
    int
        The run order value.

    Examples
    --------
    >>> _runorder_from_filename("asdf_2")
    2
    """
    return int(fn.split("_")[-1])
