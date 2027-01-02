"""Tests for patient-level genetic driver profiles."""

import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from shackett_utils.applications.genetic_drivers import (
    calculate_personalized_t_statistics,
)
from shackett_utils.statistics.hypothesis_testing import calculate_log_tstat_pvalue


def _adata_from_matrix(
    matrix: np.ndarray,
    obs: pd.DataFrame,
    var_names: list[str],
) -> AnnData:
    adata = AnnData(X=matrix, obs=obs)
    adata.var_names = var_names
    adata.obs_names = obs.index
    return adata


def _control_reference_scores(matrix: np.ndarray, is_control: np.ndarray):
    """Independent control-based z-scores matching the Forny notebook math."""
    z_scores = np.full(matrix.shape, np.nan, dtype=float)
    controls = matrix[is_control]
    n_control = int(is_control.sum())
    control_mean = controls.mean(axis=0)
    control_std = controls.std(axis=0, ddof=1)

    for sample_idx, control in enumerate(is_control):
        if control:
            control_positions = np.flatnonzero(is_control)
            loo_idx = int(np.where(control_positions == sample_idx)[0][0])
            others = np.delete(controls, loo_idx, axis=0)
            mean = others.mean(axis=0)
            std = others.std(axis=0, ddof=1)
        else:
            mean = control_mean
            std = control_std
        z_scores[sample_idx] = (matrix[sample_idx] - mean) / std

    return z_scores, n_control


def _loop_nan_mean_std_n(values: np.ndarray):
    """Column-wise mean, sample SD, and finite count from the previous loop."""
    n_obs = np.sum(np.isfinite(values), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0, ddof=1)
    mean = np.where(n_obs >= 1, mean, np.nan)
    std = np.where(n_obs >= 2, std, np.nan)
    std = np.where(std == 0, np.nan, std)
    return mean, std, n_obs


def _loop_personalized_scores(matrix: np.ndarray, reference: np.ndarray):
    """Previous per-sample leave-one-out scores used as the equivalence reference."""
    z_scores = np.full(matrix.shape, np.nan, dtype=float)
    df = np.full(matrix.shape, np.nan, dtype=float)
    reference_matrix = matrix[reference]
    full_mean, full_std, full_n = _loop_nan_mean_std_n(reference_matrix)

    non_reference = ~reference
    if non_reference.any():
        z_scores[non_reference] = (matrix[non_reference] - full_mean) / full_std
        df[non_reference] = full_n - 1

    for row_idx, sample_idx in enumerate(np.flatnonzero(reference)):
        loo_matrix = np.delete(reference_matrix, row_idx, axis=0)
        loo_mean, loo_std, loo_n = _loop_nan_mean_std_n(loo_matrix)
        z_scores[sample_idx] = (matrix[sample_idx] - loo_mean) / loo_std
        df[sample_idx] = loo_n - 1

    nlog10_pvalues = np.full(matrix.shape, np.nan, dtype=float)
    finite_df = df[np.isfinite(df)]
    for feature_df in np.unique(finite_df):
        if feature_df <= 0:
            continue
        mask = df == feature_df
        nlog10_pvalues[mask] = -calculate_log_tstat_pvalue(z_scores[mask], feature_df)
    return z_scores, nlog10_pvalues


def test_control_mask_scores_cases_against_controls_and_controls_loo():
    rng = np.random.default_rng(0)
    sample_ids = [f"S{i}" for i in range(8)]
    is_control = np.array([True, True, True, True, False, False, False, False])
    matrix = rng.normal(size=(8, 3))
    matrix[4:] += 1.5
    obs = pd.DataFrame({"is_control": is_control}, index=sample_ids)
    adata = _adata_from_matrix(matrix, obs, ["G1", "G2", "G3"])

    z_scores, nlog10_pvalues = calculate_personalized_t_statistics(
        adata,
        reference_mask="is_control",
    )
    expected_z, n_control = _control_reference_scores(matrix, is_control)

    np.testing.assert_allclose(z_scores.to_numpy().T, expected_z)
    assert list(z_scores.index) == ["G1", "G2", "G3"]
    assert list(z_scores.columns) == sample_ids

    case_p = -calculate_log_tstat_pvalue(expected_z[~is_control], n_control - 1)
    control_p = -calculate_log_tstat_pvalue(expected_z[is_control], n_control - 2)
    np.testing.assert_allclose(nlog10_pvalues.to_numpy().T[~is_control], case_p)
    np.testing.assert_allclose(nlog10_pvalues.to_numpy().T[is_control], control_p)


def test_all_sample_mask_uses_leave_one_out_for_every_sample():
    rng = np.random.default_rng(1)
    sample_ids = [f"S{i}" for i in range(6)]
    matrix = rng.normal(size=(6, 2))
    obs = pd.DataFrame(index=sample_ids)
    adata = _adata_from_matrix(matrix, obs, ["G1", "G2"])

    z_scores, _ = calculate_personalized_t_statistics(adata)

    expected = np.full(matrix.shape, np.nan)
    for sample_idx in range(matrix.shape[0]):
        others = np.delete(matrix, sample_idx, axis=0)
        expected[sample_idx] = (matrix[sample_idx] - others.mean(axis=0)) / others.std(
            axis=0, ddof=1
        )

    np.testing.assert_allclose(z_scores.to_numpy().T, expected)


def test_boolean_series_mask_matches_column_mask():
    rng = np.random.default_rng(2)
    sample_ids = [f"S{i}" for i in range(7)]
    is_control = pd.Series(
        [True, True, True, False, False, False, False],
        index=sample_ids,
        name="is_control",
    )
    matrix = rng.normal(size=(7, 2))
    obs = pd.DataFrame({"is_control": is_control}, index=sample_ids)
    adata = _adata_from_matrix(matrix, obs, ["G1", "G2"])

    from_column, _ = calculate_personalized_t_statistics(
        adata,
        reference_mask="is_control",
    )
    from_series, _ = calculate_personalized_t_statistics(
        adata,
        reference_mask=is_control,
    )
    pd.testing.assert_frame_equal(from_column, from_series)


def test_layer_is_used_when_provided():
    sample_ids = [f"S{i}" for i in range(5)]
    obs = pd.DataFrame(index=sample_ids)
    adata = _adata_from_matrix(np.zeros((5, 2)), obs, ["G1", "G2"])
    layer_matrix = np.arange(10, dtype=float).reshape(5, 2)
    adata.layers["residuals"] = layer_matrix

    z_from_layer, _ = calculate_personalized_t_statistics(
        adata,
        layer="residuals",
    )
    adata_layer = _adata_from_matrix(layer_matrix, obs, ["G1", "G2"])
    z_from_x, _ = calculate_personalized_t_statistics(adata_layer)
    pd.testing.assert_frame_equal(z_from_layer, z_from_x)


def test_requires_three_reference_samples():
    sample_ids = [f"S{i}" for i in range(4)]
    obs = pd.DataFrame(
        {"is_control": [True, True, False, False]},
        index=sample_ids,
    )
    adata = _adata_from_matrix(np.ones((4, 2)), obs, ["G1", "G2"])

    with pytest.raises(ValueError, match="at least 3 reference samples"):
        calculate_personalized_t_statistics(adata, reference_mask="is_control")


def test_missing_reference_column_raises():
    sample_ids = [f"S{i}" for i in range(4)]
    adata = _adata_from_matrix(
        np.ones((4, 2)),
        pd.DataFrame(index=sample_ids),
        ["G1", "G2"],
    )
    with pytest.raises(ValueError, match="not in adata.obs"):
        calculate_personalized_t_statistics(adata, reference_mask="is_control")


def test_series_mask_requires_matching_index():
    sample_ids = [f"S{i}" for i in range(5)]
    adata = _adata_from_matrix(
        np.arange(10, dtype=float).reshape(5, 2),
        pd.DataFrame(index=sample_ids),
        ["G1", "G2"],
    )
    mismatched = pd.Series(
        [True, True, True, False, False],
        index=list(reversed(sample_ids)),
    )
    with pytest.raises(ValueError, match="index must match"):
        calculate_personalized_t_statistics(adata, reference_mask=mismatched)


def test_array_mask_is_rejected():
    sample_ids = [f"S{i}" for i in range(5)]
    adata = _adata_from_matrix(
        np.arange(10, dtype=float).reshape(5, 2),
        pd.DataFrame(index=sample_ids),
        ["G1", "G2"],
    )
    with pytest.raises(ValueError, match="obs column name or a Series"):
        calculate_personalized_t_statistics(
            adata,
            reference_mask=np.array([True, True, True, False, False]),
        )


def test_pvalues_use_per_feature_reference_counts():
    sample_ids = [f"S{i}" for i in range(6)]
    is_control = pd.Series(
        [True, True, True, True, False, False],
        index=sample_ids,
        name="is_control",
    )
    matrix = np.array(
        [
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, np.nan],
            [4.0, 4.0],
            [10.0, 10.0],
            [11.0, 12.0],
        ]
    )
    obs = pd.DataFrame({"is_control": is_control}, index=sample_ids)
    adata = _adata_from_matrix(matrix, obs, ["complete", "missing_ref"])

    z_scores, nlog10_pvalues = calculate_personalized_t_statistics(
        adata,
        reference_mask="is_control",
    )

    case_z = z_scores["S4"].to_numpy()
    complete_p = -calculate_log_tstat_pvalue(case_z[0], 3)
    missing_p = -calculate_log_tstat_pvalue(case_z[1], 2)
    np.testing.assert_allclose(nlog10_pvalues.loc["complete", "S4"], complete_p)
    np.testing.assert_allclose(nlog10_pvalues.loc["missing_ref", "S4"], missing_p)


@pytest.mark.parametrize(
    ("use_control_mask", "missing_fraction", "loc"),
    [
        (False, 0.0, 0.0),
        (False, 0.25, 0.0),
        (True, 0.0, 0.0),
        (True, 0.25, 5.0),
    ],
)
def test_vectorized_scores_match_previous_loop(
    use_control_mask: bool,
    missing_fraction: float,
    loc: float,
):
    rng = np.random.default_rng(3)
    sample_ids = [f"S{i}" for i in range(12)]
    matrix = rng.normal(loc=loc, scale=2.0, size=(12, 6))
    if missing_fraction:
        matrix[rng.random(matrix.shape) < missing_fraction] = np.nan
    is_control = np.array([True] * 5 + [False] * 7)
    obs = pd.DataFrame({"is_control": is_control}, index=sample_ids)
    adata = _adata_from_matrix(
        matrix,
        obs,
        [f"G{i}" for i in range(6)],
    )

    reference_mask = "is_control" if use_control_mask else None
    z_scores, nlog10_pvalues = calculate_personalized_t_statistics(
        adata,
        reference_mask=reference_mask,
    )
    reference = is_control if use_control_mask else np.ones(len(sample_ids), dtype=bool)
    expected_z, expected_p = _loop_personalized_scores(matrix, reference)

    np.testing.assert_allclose(
        z_scores.to_numpy().T,
        expected_z,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        nlog10_pvalues.to_numpy().T,
        expected_p,
        rtol=1e-12,
        atol=1e-12,
    )


def test_all_nan_feature_returns_nan_without_warning():
    sample_ids = [f"S{i}" for i in range(5)]
    matrix = np.array(
        [
            [1.0, np.nan],
            [2.0, np.nan],
            [3.0, np.nan],
            [4.0, np.nan],
            [5.0, np.nan],
        ]
    )
    adata = _adata_from_matrix(
        matrix,
        pd.DataFrame(index=sample_ids),
        ["observed", "missing"],
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        z_scores, nlog10_pvalues = calculate_personalized_t_statistics(adata)

    assert z_scores.loc["missing"].isna().all()
    assert nlog10_pvalues.loc["missing"].isna().all()
    assert z_scores.loc["observed"].notna().all()


def test_non_bool_mask_raises():
    sample_ids = [f"S{i}" for i in range(5)]
    obs = pd.DataFrame(
        {"group": ["control", "control", "control", "case", "case"]},
        index=sample_ids,
    )
    adata = _adata_from_matrix(np.arange(10, dtype=float).reshape(5, 2), obs, ["G1", "G2"])

    with pytest.raises(ValueError, match="reference_mask must contain boolean or 0/1"):
        calculate_personalized_t_statistics(adata, reference_mask="group")


def test_nonfinite_values_are_scored_as_missing():
    sample_ids = [f"S{i}" for i in range(6)]
    finite_matrix = np.array(
        [
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
            [4.0, 4.0],
            [10.0, 10.0],
            [11.0, 12.0],
        ]
    )
    missing_matrix = finite_matrix.copy()
    missing_matrix[4, 0] = np.nan
    inf_matrix = finite_matrix.copy()
    inf_matrix[4, 0] = -np.inf
    obs = pd.DataFrame(index=sample_ids)

    missing_z, missing_p = calculate_personalized_t_statistics(
        _adata_from_matrix(missing_matrix, obs, ["G1", "G2"])
    )
    inf_adata = _adata_from_matrix(inf_matrix, obs, ["G1", "G2"])
    inf_z, inf_p = calculate_personalized_t_statistics(inf_adata)

    pd.testing.assert_frame_equal(inf_z, missing_z)
    pd.testing.assert_frame_equal(inf_p, missing_p)
    assert np.isnan(inf_z.loc["G1", "S4"])
    assert np.isnan(inf_p.loc["G1", "S4"])
    assert np.isneginf(inf_adata.X[4, 0])


def test_obsm_layer_uses_obsm_feature_names():
    sample_ids = [f"S{i}" for i in range(5)]
    obs = pd.DataFrame(index=sample_ids)
    adata = _adata_from_matrix(np.zeros((5, 2)), obs, ["G1", "G2"])
    embedding = pd.DataFrame(
        np.arange(15, dtype=float).reshape(5, 3),
        index=sample_ids,
        columns=["PC1", "PC2", "PC3"],
    )
    adata.obsm["embedding"] = embedding

    z_scores, _ = calculate_personalized_t_statistics(adata, layer="embedding")
    expected, _ = calculate_personalized_t_statistics(
        _adata_from_matrix(embedding.to_numpy(), obs, ["PC1", "PC2", "PC3"])
    )

    assert list(z_scores.index) == ["PC1", "PC2", "PC3"]
    pd.testing.assert_frame_equal(z_scores, expected)


def test_integer_zero_one_mask_is_accepted():
    rng = np.random.default_rng(4)
    sample_ids = [f"S{i}" for i in range(6)]
    is_control = pd.Series([1, 1, 1, 0, 0, 0], index=sample_ids, name="is_control")
    matrix = rng.normal(size=(6, 2))
    obs = pd.DataFrame({"is_control": is_control}, index=sample_ids)
    adata = _adata_from_matrix(matrix, obs, ["G1", "G2"])

    from_integer, _ = calculate_personalized_t_statistics(
        adata,
        reference_mask="is_control",
    )
    from_boolean, _ = calculate_personalized_t_statistics(
        adata,
        reference_mask=is_control.astype(bool),
    )
    pd.testing.assert_frame_equal(from_integer, from_boolean)
