"""
Validate loaded studies against dataset and analysis specs.
"""

from typing import Iterable, Union

import pandas as pd
from anndata import AnnData
from mudata import MuData

from shackett_utils.datasets.constants import (
    CAUSAL_GENE_CONTRACT_OBS_COLUMNS,
    TRUTH_TIERS,
)


def validate_dataset(data: Union[MuData, AnnData]) -> None:
    """
    Check the generic loader contract.

    This spec is for comparing loaded studies: each modality is an AnnData
    object whose feature index is named for the deposit's native ontology.
    Identifier standardization happens downstream. It does not require the
    causal-gene contract fields.

    Parameters
    ----------
    data : MuData or AnnData
        Loaded study. MuData objects are checked per modality. AnnData is
        accepted for unimodal studies.

    Raises
    ------
    ValueError
        If feature index names are missing or invalid.
    TypeError
        If ``data`` is not an AnnData or MuData object.
    """
    for modality_name, adata in _iter_modalities(data):
        _validate_var_index(adata.var, modality_name)


def validate_causal_gene_contract(data: Union[MuData, AnnData]) -> None:
    """
    Check the optional causal-gene contract used by one analysis.

    Datasets that will be used to map omics profiles to causal genes and
    compare those calls with gene rankings should satisfy this contract.
    Other datasets do not need to.

    Parameters
    ----------
    data : MuData or AnnData
        Loaded study, already expected to pass ``validate_dataset()``.

    Raises
    ------
    ValueError
        If causal-gene contract columns are missing or invalid.
    TypeError
        If ``data`` is not an AnnData or MuData object.
    """
    validate_dataset(data)
    for modality_name, adata in _iter_modalities(data):
        _validate_causal_gene_contract_obs(adata.obs, modality_name)


def _iter_modalities(
    data: Union[MuData, AnnData],
) -> Iterable[tuple[str, AnnData]]:
    if isinstance(data, MuData):
        if len(data.mod) == 0:
            raise ValueError("MuData object has no modalities.")
        return data.mod.items()
    if isinstance(data, AnnData):
        return (("adata", data),)
    raise TypeError("Dataset validators expect a MuData or AnnData object.")


def _validate_causal_gene_contract_obs(
    obs: pd.DataFrame,
    modality_name: str,
) -> None:
    missing = [
        col for col in CAUSAL_GENE_CONTRACT_OBS_COLUMNS if col not in obs.columns
    ]
    if missing:
        raise ValueError(
            f"{modality_name} obs is missing causal-gene contract columns: {missing}."
        )

    invalid_tiers = sorted(
        set(obs["truth_tier"].dropna().astype(str)) - set(TRUTH_TIERS)
    )
    if invalid_tiers:
        raise ValueError(
            f"{modality_name} obs has invalid truth_tier values: {invalid_tiers}."
        )
    if obs["truth_tier"].isna().any():
        raise ValueError(f"{modality_name} obs has missing truth_tier values.")

    if obs["is_control"].isna().any():
        raise ValueError(f"{modality_name} obs has missing is_control values.")
    if not pd.api.types.is_bool_dtype(obs["is_control"]):
        raise ValueError(f"{modality_name} obs column is_control must be boolean.")


def _validate_var_index(var: pd.DataFrame, modality_name: str) -> None:
    index_name = var.index.name
    if index_name is None or str(index_name).strip() == "":
        raise ValueError(
            f"{modality_name} var index must be named for the deposit's "
            f"native feature ontology; got {index_name!r}."
        )
