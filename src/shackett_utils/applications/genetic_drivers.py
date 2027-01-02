"""
Patient-level molecular profiles for genetic driver recovery.

Public Functions
----------------
calculate_personalized_t_statistics
    Score each sample against a reference distribution, with leave-one-out
    for samples that belong to the reference.
"""

from typing import Optional, Union

import numpy as np
import pandas as pd
from anndata import AnnData

from shackett_utils.genomics.adata_utils import get_adata_features_and_data
from shackett_utils.statistics.hypothesis_testing import calculate_log_tstat_pvalue

ReferenceMask = Union[str, pd.Series]

MIN_REFERENCE_SAMPLES = 3


def calculate_personalized_t_statistics(
    adata: AnnData,
    layer: Optional[str] = None,
    reference_mask: Optional[ReferenceMask] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate patient-level t-statistics (z-scores) for each feature.

    Samples outside the reference mask are scored against the full reference
    mean and standard deviation. Samples inside the mask are scored
    leave-one-out against the other reference samples.

    Parameters
    ----------
    adata : AnnData
        AnnData object with samples in ``obs`` and features in ``var``.
    layer : str or None, default=None
        Layer to score. ``None`` uses ``adata.X``. A string may name a key in
        ``adata.layers`` or ``adata.obsm``.
    reference_mask : str, Series, or None, default=None
        Samples that form the reference distribution. A string is treated as an
        ``obs`` column. A Series must use ``adata.obs_names`` as its index.
        ``True`` or ``1`` marks a reference sample. ``None`` uses every sample,
        so every score is leave-one-out. Requires at least 3 reference samples
        so each leave-one-out reference still has 2 or more observations.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Wide matrices (features x samples):
        - t-statistics (z-scores) per sample and feature.
        - -log10 p-values. Each feature uses ``n - 1`` degrees of freedom,
          where ``n`` is the number of finite reference values used for that
          score.
        Non-finite input values are treated as missing and scored as NaN.
    """
    feature_names, matrix = _adata_features_and_matrix(adata, layer)
    reference = _resolve_reference_mask(adata, reference_mask)
    n_reference = int(reference.sum())
    if n_reference < MIN_REFERENCE_SAMPLES:
        raise ValueError(
            f"Need at least {MIN_REFERENCE_SAMPLES} reference samples; "
            f"got {n_reference}."
        )

    z_scores = np.full(matrix.shape, np.nan, dtype=float)
    df = np.full(matrix.shape, np.nan, dtype=float)

    reference_matrix = matrix[reference]
    full_mean, full_std, full_n, full_m2 = _nan_moments(reference_matrix)

    non_reference = ~reference
    if non_reference.any():
        z_scores[non_reference] = _z_scores(
            matrix[non_reference],
            full_mean,
            full_std,
        )
        df[non_reference] = full_n - 1

    loo_mean, loo_std, loo_n = _loo_mean_std_n(
        reference_matrix,
        full_mean,
        full_n,
        full_m2,
    )
    z_scores[reference] = _z_scores(reference_matrix, loo_mean, loo_std)
    df[reference] = loo_n - 1

    return (
        _wide_frame(z_scores, feature_names, adata.obs_names),
        _wide_frame(_nlog10_pvalues(z_scores, df), feature_names, adata.obs_names),
    )


def _adata_features_and_matrix(
    adata: AnnData,
    layer: Optional[str],
) -> tuple[pd.Index, np.ndarray]:
    """Return feature names and a dense sample x feature matrix."""
    feature_names, data_matrix = get_adata_features_and_data(adata, layer)
    matrix = np.array(data_matrix, dtype=float, copy=True)
    matrix[~np.isfinite(matrix)] = np.nan
    return pd.Index(feature_names), matrix


def _resolve_reference_mask(
    adata: AnnData,
    reference_mask: Optional[ReferenceMask],
) -> np.ndarray:
    """Convert a reference mask into a boolean array aligned to ``adata.obs``."""
    n_obs = adata.n_obs
    if reference_mask is None:
        return np.ones(n_obs, dtype=bool)

    if isinstance(reference_mask, str):
        if reference_mask not in adata.obs.columns:
            raise ValueError(
                f"reference_mask column {reference_mask!r} is not in adata.obs."
            )
        values = adata.obs[reference_mask]
    elif isinstance(reference_mask, pd.Series):
        if not reference_mask.index.equals(adata.obs_names):
            raise ValueError(
                "reference_mask Series index must match adata.obs_names."
            )
        values = reference_mask
    else:
        raise ValueError(
            "reference_mask must be an obs column name or a Series "
            "indexed by adata.obs_names."
        )

    return _boolean_mask_values(values, adata.obs_names)


def _boolean_mask_values(values: pd.Series, index: pd.Index) -> np.ndarray:
    """Convert mask values to bool, accepting only boolean or 0/1 entries."""
    series = pd.Series(values, index=index)
    if series.isna().any():
        raise ValueError("reference_mask contains missing values.")

    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any() or not numeric.isin([0, 1]).all():
        raise ValueError(
            "reference_mask must contain boolean or 0/1 values."
        )
    return numeric.to_numpy(dtype=bool)


def _nan_moments(
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise mean, sample SD, finite count, and sum of squared deviations."""
    finite = np.isfinite(values)
    n_obs = finite.sum(axis=0).astype(float)
    filled = np.where(finite, values, 0.0)
    mean = np.full(values.shape[1], np.nan, dtype=float)
    np.divide(filled.sum(axis=0), n_obs, out=mean, where=n_obs >= 1)

    centered = np.where(finite, values - mean, 0.0)
    m2 = np.sum(centered ** 2, axis=0)
    std = np.full(values.shape[1], np.nan, dtype=float)
    enough = n_obs >= 2
    std[enough] = np.sqrt(m2[enough] / (n_obs[enough] - 1))
    std = np.where(std == 0, np.nan, std)
    return mean, std, n_obs, m2


def _loo_mean_std_n(
    values: np.ndarray,
    mean: np.ndarray,
    n_obs: np.ndarray,
    m2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leave-one-out mean, sample SD, and finite count for each reference row."""
    finite = np.isfinite(values)
    n_loo = n_obs - finite
    mean_loo = np.full(values.shape, np.nan, dtype=float)
    m2_loo = np.full(values.shape, np.nan, dtype=float)

    reuse = ~finite
    mean_loo[reuse] = np.broadcast_to(mean, values.shape)[reuse]
    m2_loo[reuse] = np.broadcast_to(m2, values.shape)[reuse]

    take = finite & (n_loo >= 1)
    n_broadcast = np.broadcast_to(n_obs, values.shape)
    mean_broadcast = np.broadcast_to(mean, values.shape)
    m2_broadcast = np.broadcast_to(m2, values.shape)
    mean_loo[take] = (
        (n_broadcast[take] * mean_broadcast[take]) - values[take]
    ) / n_loo[take]
    m2_loo[take] = m2_broadcast[take] - (
        (values[take] - mean_broadcast[take]) * (values[take] - mean_loo[take])
    )
    m2_loo = np.where(m2_loo < 0, 0.0, m2_loo)

    std_loo = np.full(values.shape, np.nan, dtype=float)
    enough = n_loo >= 2
    std_loo[enough] = np.sqrt(m2_loo[enough] / (n_loo[enough] - 1))
    std_loo = np.where(std_loo == 0, np.nan, std_loo)
    return mean_loo, std_loo, n_loo


def _z_scores(
    values: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Z-score a sample x feature block against a reference mean and SD."""
    z_scores = (values - mean) / std
    return np.where(np.isfinite(values), z_scores, np.nan)


def _nlog10_pvalues(z_scores: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Convert z-scores to -log10 two-tailed t p-values with per-feature df."""
    z_scores = np.asarray(z_scores, dtype=float)
    df = np.broadcast_to(np.asarray(df, dtype=float), z_scores.shape)
    result = np.full(z_scores.shape, np.nan, dtype=float)

    finite_df = df[np.isfinite(df)]
    if finite_df.size == 0:
        return result

    for feature_df in np.unique(finite_df):
        if feature_df <= 0:
            continue
        mask = df == feature_df
        log10_p = calculate_log_tstat_pvalue(z_scores[mask], feature_df)
        result[mask] = -1 * np.asarray(log10_p, dtype=float)

    return result


def _wide_frame(
    values: np.ndarray,
    feature_names: pd.Index,
    sample_names: pd.Index,
) -> pd.DataFrame:
    """Return a feature x sample DataFrame."""
    return pd.DataFrame(
        values.T,
        index=feature_names,
        columns=sample_names,
    )
