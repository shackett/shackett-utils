"""
Load the genetic-anchored rare-disease omics studies together.

Public Functions
----------------
load_genetic_anchored_omics_datasets
    Load Forny, Correia, and Kopajtich as MuData objects.
"""

from typing import Dict, Mapping, Optional, Union

from anndata import AnnData
from mudata import MuData

from shackett_utils.datasets.correia import load_correia, normalize_correia
from shackett_utils.datasets.forny import load_forny, normalize_forny
from shackett_utils.datasets.kopajtich import load_kopajtich, normalize_kopajtich
from shackett_utils.datasets.validate import (
    validate_causal_gene_contract,
    validate_dataset,
)

GENETIC_ANCHORED_STUDIES = (
    "forny",
    "correia",
    "kopajtich",
)


def load_genetic_anchored_omics_datasets(
    data_dirs: Optional[Mapping[str, str]] = None,
    normalize: bool = True,
) -> Dict[str, MuData]:
    """
    Load the genetic-anchored omics studies as MuData objects.

    Parameters
    ----------
    data_dirs : Mapping[str, str] or None, default=None
        Study name to data directory. Supported names are ``forny``,
        ``correia``, and ``kopajtich``. ``None`` loads every study from
        ``~/Desktop/DATA/shackett_datasets/<study>``.
    normalize : bool, default=True
        If True, run each study's ``normalize_*`` function after loading.

    Returns
    -------
    Dict[str, MuData]
        Loaded studies keyed by study name. Correia is wrapped as a
        unimodal proteomics MuData object.
    """
    if data_dirs is None:
        data_dirs = {study_name: None for study_name in GENETIC_ANCHORED_STUDIES}
    _validate_study_dirs(data_dirs)
    datasets = {}
    for study_name, data_dir in data_dirs.items():
        datasets[study_name] = _load_study(
            study_name,
            data_dir,
            normalize=normalize,
        )
    return datasets


def _validate_study_dirs(data_dirs: Mapping[str, Optional[str]]) -> None:
    """
    Check that requested study names are supported.

    Parameters
    ----------
    data_dirs : Mapping[str, str]
        Study name to data directory.

    Raises
    ------
    ValueError
        If no studies are requested or a study name is unknown.
    """
    if not data_dirs:
        raise ValueError(
            "Provide at least one study directory for "
            f"{list(GENETIC_ANCHORED_STUDIES)}."
        )
    unknown = sorted(set(data_dirs) - set(GENETIC_ANCHORED_STUDIES))
    if unknown:
        raise ValueError(
            "Unknown genetic-anchored studies: "
            f"{unknown}. Supported studies are {list(GENETIC_ANCHORED_STUDIES)}."
        )


def _load_study(
    study_name: str,
    data_dir: Optional[str],
    normalize: bool,
) -> MuData:
    """
    Load one study, optionally normalize it, and return MuData.

    Parameters
    ----------
    study_name : str
        One of ``forny``, ``correia``, or ``kopajtich``.
    data_dir : str
        Study data directory.
    normalize : bool
        Whether to run the study-specific normalization.

    Returns
    -------
    MuData
        Loaded study that passes the dataset and causal-gene contracts.
    """
    loaded = _load_native_study(study_name, data_dir)
    if normalize:
        loaded = _normalize_native_study(study_name, loaded)
    mdata = _as_mudata(loaded)
    validate_dataset(mdata)
    validate_causal_gene_contract(mdata)
    return mdata


def _load_native_study(
    study_name: str,
    data_dir: Optional[str],
) -> Union[MuData, AnnData]:
    """
    Call the study-specific loader.

    Parameters
    ----------
    study_name : str
        Study name.
    data_dir : str
        Study data directory.

    Returns
    -------
    MuData or AnnData
        Native loader output.
    """
    if study_name == "forny":
        return load_forny(data_dir)
    if study_name == "correia":
        return load_correia(data_dir)
    return load_kopajtich(data_dir)


def _normalize_native_study(
    study_name: str,
    loaded: Union[MuData, AnnData],
) -> Union[MuData, AnnData]:
    """
    Call the study-specific normalizer on the native loader output.

    Parameters
    ----------
    study_name : str
        Study name.
    loaded : MuData or AnnData
        Native loader output.

    Returns
    -------
    MuData or AnnData
        Normalized study.
    """
    if study_name == "forny":
        return normalize_forny(loaded)
    if study_name == "correia":
        return normalize_correia(loaded)
    return normalize_kopajtich(loaded)


def _as_mudata(loaded: Union[MuData, AnnData]) -> MuData:
    """
    Wrap unimodal AnnData as MuData.

    Parameters
    ----------
    loaded : MuData or AnnData
        Native loader output.

    Returns
    -------
    MuData
        MuData object. AnnData inputs become a ``proteomics`` modality.
    """
    if isinstance(loaded, MuData):
        return loaded
    return MuData({"proteomics": loaded})
