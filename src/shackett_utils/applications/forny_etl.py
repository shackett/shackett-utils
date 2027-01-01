"""
Extract, transform, and load the Forny 2023 dataset.

This module provides ETL pipelines for the multi-omics dataset from Forny et al. 2023,
combining transcriptomics, proteomics, and phenotype data into a MuData object.

Public Functions
----------------
forny_etl_and_normalize
    Load supplemental data, build MuData, and normalize in-place.
"""

import pandas as pd
from mudata import MuData
from sklearn.impute import KNNImputer

import shackett_utils.genomics.adata_processing as processing
from shackett_utils.applications import forny_imputation
from shackett_utils.datasets.constants import CAUSAL_GENE_CONTRACT_OBS_COLUMNS
from shackett_utils.datasets.forny import load_forny, normalize_forny
from shackett_utils.statistics import transform


def forny_etl_and_normalize(supplemental_data_dir: str | None = None) -> MuData:
    """
    Load the Forny 2023 dataset and return a normalized MuData object.

    Parameters
    ----------
    supplemental_data_dir : str or None, default=None
        Path to the directory containing the Forny supplemental files.
        ``None`` uses ``~/Desktop/DATA/shackett_datasets/forny``.

    Returns
    -------
    MuData
        MuData object with transcriptomics and proteomics modalities, phenotypes
        in obs, and log2-centered normalized layers.
    """
    mdata = load_forny(supplemental_data_dir)
    phenotypes_df = _load_phenotypes(
        mdata.uns["raw_phenotypes"],
        mdata.uns["proteomics_runorder"],
    )
    mdata = _assign_processed_phenotypes(mdata, phenotypes_df)
    _normalize_forny_mudata(mdata)
    mdata.uns.pop("raw_phenotypes", None)
    mdata.uns.pop("proteomics_runorder", None)

    return mdata


def _assign_processed_phenotypes(
    mdata: MuData,
    phenotypes_df: pd.DataFrame,
) -> MuData:
    """
    Replace modality obs with imputed and transformed phenotypes.

    Rebuilds the MuData object so global obs matches the processed modality
    metadata.

    Parameters
    ----------
    mdata : MuData
        MuData whose modality obs should be replaced.
    phenotypes_df : pd.DataFrame
        Processed phenotypes indexed by patient_id.

    Returns
    -------
    MuData
        MuData with processed sample metadata.
    """
    for modality_name in ("transcriptomics", "proteomics"):
        adata = mdata[modality_name]
        modality_phenotypes = phenotypes_df.loc[
            phenotypes_df.index.isin(adata.obs_names)
        ]
        preserved_columns = [
            column_name
            for column_name in CAUSAL_GENE_CONTRACT_OBS_COLUMNS
            if column_name in adata.obs.columns
        ]
        preserved_obs = adata.obs.loc[:, preserved_columns].copy()
        adata.obs = modality_phenotypes.loc[adata.obs_names]
        for column_name in preserved_columns:
            adata.obs[column_name] = preserved_obs[column_name]

    rebuilt = MuData({name: mdata.mod[name] for name in mdata.mod})
    rebuilt.uns = mdata.uns.copy()
    return rebuilt


def _load_phenotypes(
    phenotypes_df: pd.DataFrame,
    run_order: pd.Series,
    max_missing: int = 180,
) -> pd.DataFrame:
    """
    Process phenotypes: select continuous measures, impute, transform, and merge.

    Parameters
    ----------
    phenotypes_df : pd.DataFrame
        Raw phenotypes from the supplemental Excel file (indexed by patient_id).
    run_order : pd.Series
        Proteomics run order keyed by patient_id.
    max_missing : int, optional
        Maximum number of missing values allowed for a continuous measure to be
        included. Default is 180.

    Returns
    -------
    pd.DataFrame
        Processed phenotypes with binary variables, imputed/transformed continuous
        variables, and proteomics_runorder.
    """
    # select continuous phenotypes without too many missing values
    continuous_df = forny_imputation._select_continuous_measures(
        phenotypes_df, max_missing=max_missing
    )

    # identify transformations which improve variable normality
    normalizing_transforms = {}
    for col in continuous_df.columns:
        normalizing_transforms[col] = transform.best_normalizing_transform(
            continuous_df[col]
        )["best"]

    func_transform_dict = {
        col: transform.transform_func_map[trans]
        for col, trans in normalizing_transforms.items()
    }

    # Apply transformation
    transformed_df = forny_imputation.transform_columns(
        continuous_df, func_transform_dict
    )

    # Create the imputer
    imputer = KNNImputer(n_neighbors=5, weights="uniform")

    # Fit and transform the data
    imputed_array = imputer.fit_transform(transformed_df)
    imputed_df = pd.DataFrame(
        imputed_array, columns=transformed_df.columns, index=transformed_df.index
    )

    binary_phenotypes = phenotypes_df[
        [
            col
            for col in phenotypes_df.columns
            if phenotypes_df[col].dropna().nunique() == 2
        ]
    ]

    # create a table of phenotypes
    return (
        pd.concat([binary_phenotypes, imputed_df], axis=1)
        # add proteomics run order since this is a batch effect in the proteomics data
        .join(run_order, how="left")
    )


def _normalize_forny_mudata(
    mdata: MuData,
    read_cutoff: int = 400,
) -> None:
    """
    Filter and normalize the Forny MuData in-place.

    Applies count filtering, log2 transform, and row/column centering as per
    the Forny paper methods.

    Parameters
    ----------
    mdata : MuData
        MuData to normalize (modified in-place).
    read_cutoff : int, optional
        Minimum total counts for transcriptomics features to retain.
        Default is 400.
    """
    # filter to drop features with low counts
    processing.filter_features_by_counts(
        mdata["transcriptomics"], min_counts=read_cutoff
    )
    normalize_forny(mdata)

    return None
