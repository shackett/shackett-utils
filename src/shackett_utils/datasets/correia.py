"""
Load the Correia et al. 2024 fibroblast proteomics dataset as deposited.

Public Functions
----------------
load_correia
    Read supplemental Excel files and return the raw log2 LFQ matrix.
normalize_correia
    Add sample median-centered values without changing deposited values.
"""

import os
import re
from typing import Any, Dict

import numpy as np
import pandas as pd
from anndata import AnnData

from shackett_utils.datasets.constants import CORREIA_SUPPLEMENTAL_DATA_FILES
from shackett_utils.datasets.validate import validate_dataset

_SAMPLE_ID_PATTERN = re.compile(r"^[CP]\d+$")
_MATRIX_SAMPLE_PATTERN = re.compile(r"^([CP]\d+)(?: \(VUS\))?$")


def load_correia(data_dir: str) -> AnnData:
    """
    Load the Correia 2024 dataset with values as deposited.

    Reads Supplemental Data Files 1 and 2, keeps the unfiltered log2 LFQ
    matrix, and annotates causal genes. Does not impute, log-transform, or
    batch-correct.

    Parameters
    ----------
    data_dir : str
        Path to the directory containing the Correia supplemental Excel files.

    Returns
    -------
    AnnData
        AnnData with samples in obs, majority protein IDs in var, and
        deposited log2 intensities in ``.X``. Missing detections stay NaN.
        Sample obs includes disease group and technical batch.
    """
    supplemental_data = _load_supplemental_data(_get_supplemental_data_paths(data_dir))
    sample_obs = _build_correia_obs(
        supplemental_data["patients"],
        supplemental_data["sample_ids"],
    )
    adata = _load_correia_anndata(supplemental_data["proteomics"], sample_obs)
    validate_dataset(adata)
    return adata


def normalize_correia(adata: AnnData) -> AnnData:
    """
    Add Correia sample median-centered values and leave deposited values in ``.X``.

    Parameters
    ----------
    adata : AnnData
        AnnData returned by ``load_correia()``.

    Returns
    -------
    AnnData
        The same object with a ``median_centered`` layer added.
    """
    values = np.asarray(adata.X, dtype=float)
    sample_medians = np.nanmedian(values, axis=1, keepdims=True)
    adata.layers["median_centered"] = values - sample_medians
    return adata


def _get_supplemental_data_paths(
    supplemental_data_dir: str,
) -> Dict[str, Dict[str, Any]]:
    """
    Resolve paths to supplemental data files and validate they exist.

    Parameters
    ----------
    supplemental_data_dir : str
        Base directory containing the supplemental Excel files.

    Returns
    -------
    Dict[str, Dict[str, Any]]
        Dict mapping data type to {"path": str, "sheet": str}.

    Raises
    ------
    FileNotFoundError
        If any required file is missing.
    """
    supplemental_data_paths = {
        name: {
            "path": os.path.join(supplemental_data_dir, spec["file"]),
            "sheet": spec["sheet"],
        }
        for name, spec in CORREIA_SUPPLEMENTAL_DATA_FILES.items()
    }

    missing_files = [
        spec
        for spec in supplemental_data_paths.values()
        if not os.path.isfile(spec["path"])
    ]
    if missing_files:
        raise FileNotFoundError(
            "The following files were not found: "
            f"{missing_files}. Please download Supplemental Data Files 1 and 2 "
            f"from the Correia paper and place them in the {supplemental_data_dir} "
            "directory."
        )

    return supplemental_data_paths


def _load_supplemental_data(
    supplemental_data_paths: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Load and format Correia supplemental Excel files.

    Parameters
    ----------
    supplemental_data_paths : Dict[str, Dict[str, Any]]
        Dict mapping data type to {"path": str, "sheet": str}.

    Returns
    -------
    Dict[str, Any]
        Patient table, proteomics table, and cleaned sample IDs from the matrix.
    """
    patients = pd.read_excel(
        supplemental_data_paths["patients"]["path"],
        sheet_name=supplemental_data_paths["patients"]["sheet"],
        header=1,
    )
    proteomics = pd.read_excel(
        supplemental_data_paths["proteomics"]["path"],
        sheet_name=supplemental_data_paths["proteomics"]["sheet"],
        header=1,
    )
    sample_ids = _matrix_sample_ids(proteomics.columns)
    return {
        "patients": patients,
        "proteomics": proteomics,
        "sample_ids": sample_ids,
    }


def _matrix_sample_ids(columns: pd.Index) -> pd.Index:
    """
    Extract cleaned sample IDs from Data File 2 column names.

    Parameters
    ----------
    columns : pd.Index
        Column names from the raw proteomics table.

    Returns
    -------
    pd.Index
        Sample IDs with VUS suffixes removed, in matrix order.
    """
    sample_ids = []
    for column_name in columns:
        match = _MATRIX_SAMPLE_PATTERN.fullmatch(str(column_name).strip())
        if match:
            sample_ids.append(match.group(1))
    if not sample_ids:
        raise ValueError("Correia Data File 2 has no sample intensity columns.")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Correia Data File 2 has duplicate sample columns.")
    return pd.Index(sample_ids, name="sample_id")


def _clean_sample_id(sample_label: Any) -> str:
    """
    Normalize a Data File 1 sample label to the matrix sample ID.

    Parameters
    ----------
    sample_label : Any
        Sample value from the patient table.

    Returns
    -------
    str
        Sample ID without surrounding whitespace or a trailing asterisk.
    """
    return str(sample_label).strip().rstrip("*")


def _clean_causal_gene(gene_label: Any) -> Any:
    """
    Strip VUS markers from a causal gene label.

    Parameters
    ----------
    gene_label : Any
        Gene value from the patient table.

    Returns
    -------
    Any
        HGNC symbol, or NA for controls and missing genes.
    """
    if pd.isna(gene_label):
        return pd.NA
    gene = str(gene_label).replace("(VUS)", "").strip()
    if gene == "" or gene.lower() == "control":
        return pd.NA
    return gene


def _build_correia_obs(
    patients_df: pd.DataFrame,
    sample_ids: pd.Index,
) -> pd.DataFrame:
    """
    Build sample metadata for the samples present in the raw matrix.

    Repeated people are resolved by keeping the sample retained in Data File 2.
    For P64/P70 that is P70; P30 and P50 are absent from the raw matrix.

    Parameters
    ----------
    patients_df : pd.DataFrame
        Data File 1 patient and control table.
    sample_ids : pd.Index
        Sample IDs present in Data File 2.

    Returns
    -------
    pd.DataFrame
        Sample metadata indexed by sample_id, including disease group and
        technical batch.
    """
    annotated = patients_df.copy()
    annotated["sample_id"] = annotated["Sample"].map(_clean_sample_id)
    annotated = annotated.loc[
        annotated["sample_id"].map(
            lambda sample_id: bool(_SAMPLE_ID_PATTERN.fullmatch(sample_id))
        )
    ]
    annotated = annotated.drop_duplicates(subset=["sample_id"], keep="first")
    annotated = annotated.set_index("sample_id")

    missing_samples = [
        sample_id for sample_id in sample_ids if sample_id not in annotated.index
    ]
    if missing_samples:
        raise ValueError(
            "Correia Data File 1 is missing annotations for matrix samples: "
            f"{missing_samples}."
        )

    sample_obs = annotated.loc[sample_ids].copy()
    sample_obs["technical_batch"] = sample_obs["Batch"]
    sample_obs["disease_group"] = sample_obs["Group"]
    sample_obs["is_control"] = sample_obs["Group"].eq("Control")
    sample_obs["causal_gene"] = sample_obs["Gene"].map(_clean_causal_gene)
    sample_obs.loc[sample_obs["is_control"], "causal_gene"] = pd.NA
    sample_obs["truth_tier"] = "diagnosed"
    sample_obs.loc[sample_obs["is_control"], "truth_tier"] = "none"
    vus_mask = sample_obs["Group"].astype(str).str.contains("VUS") | sample_obs[
        "Gene"
    ].astype(str).str.contains("VUS")
    sample_obs.loc[vus_mask, "truth_tier"] = "vus"
    sample_obs.index.name = "sample_id"
    return sample_obs


def _load_correia_anndata(
    proteomics_df: pd.DataFrame,
    sample_obs: pd.DataFrame,
) -> AnnData:
    """
    Build AnnData from the raw Correia proteomics matrix.

    Parameters
    ----------
    proteomics_df : pd.DataFrame
        Data File 2 table with sample intensities and protein annotations.
    sample_obs : pd.DataFrame
        Sample metadata indexed by sample_id.

    Returns
    -------
    AnnData
        AnnData with majority protein IDs as the feature index.
    """
    sample_columns = []
    for column_name in proteomics_df.columns:
        match = _MATRIX_SAMPLE_PATTERN.fullmatch(str(column_name).strip())
        if match:
            sample_columns.append(column_name)

    intensity_df = proteomics_df.loc[:, sample_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    intensity_df.columns = sample_obs.index

    majority_ids = proteomics_df["Majority protein IDs"].astype(str)
    if majority_ids.duplicated().any():
        raise ValueError("Correia Data File 2 has duplicate Majority protein IDs.")

    metadata_columns = [
        column_name
        for column_name in proteomics_df.columns
        if column_name not in sample_columns
    ]
    var = proteomics_df.loc[:, metadata_columns].copy()
    var.index = pd.Index(majority_ids, name="uniprot")

    adata = AnnData(
        X=intensity_df.to_numpy(dtype=float).T,
        obs=sample_obs,
        var=var,
    )
    return adata
