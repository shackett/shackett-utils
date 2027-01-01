"""
Validate loaded studies against dataset and analysis specs.
"""

import gzip
import os
import shutil
import tempfile
import zipfile
from typing import Iterable, Mapping, Union

import pandas as pd
from anndata import AnnData
from mudata import MuData

from shackett_utils.datasets.constants import (
    CAUSAL_GENE_CONTRACT_OBS_COLUMNS,
    TRUTH_TIERS,
)
from shackett_utils.utils.io_utils import (
    download_url,
    extract_zip_member,
)


def ensure_required_files(
    data_dir: str,
    required_files: Mapping[str, Mapping[str, str]],
    download: bool = True,
) -> None:
    """
    Make sure required dataset files are present in ``data_dir``.

    Missing files are downloaded from their original URLs when possible.
    Archive members are extracted from the source zip. Files that need a
    manual extraction step are left for the caller and reported with the
    original URL.

    Parameters
    ----------
    data_dir : str
        Directory that should contain the study files.
    required_files : Mapping[str, Mapping[str, str]]
        Local filename to source metadata. Each value must include ``url``.
        Optional keys are ``archive_member``, ``gzip``, ``timeout``,
        and ``prepare``.
    download : bool, default=True
        If True, download or extract missing files that can be obtained
        automatically.

    Raises
    ------
    FileNotFoundError
        If any required file is still missing. The error lists each missing
        path, its source URL, and any extraction step.
    """
    missing = _missing_required_files(data_dir, required_files)
    download_error = None
    if missing and download:
        try:
            _download_missing_required_files(data_dir, required_files, missing)
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            download_error = exc
        missing = _missing_required_files(data_dir, required_files)
    if not missing:
        return
    raise FileNotFoundError(
        _missing_required_files_message(
            data_dir,
            required_files,
            missing,
            download_error,
        )
    )


def _missing_required_files(
    data_dir: str,
    required_files: Mapping[str, Mapping[str, str]],
) -> list[str]:
    return [
        filename
        for filename in required_files
        if not os.path.isfile(os.path.join(data_dir, filename))
    ]


def _download_missing_required_files(
    data_dir: str,
    required_files: Mapping[str, Mapping[str, str]],
    missing: list[str],
) -> None:
    os.makedirs(data_dir, exist_ok=True)
    archive_paths: dict[str, str] = {}
    try:
        for filename in missing:
            spec = required_files[filename]
            if spec.get("prepare"):
                continue
            dest_path = os.path.join(data_dir, filename)
            archive_member = spec.get("archive_member")
            timeout = int(spec.get("timeout", 30))
            if archive_member:
                archive_url = spec["url"]
                if archive_url not in archive_paths:
                    archive_paths[archive_url] = _download_archive(
                        archive_url,
                        timeout=timeout,
                    )
                extract_zip_member(
                    archive_paths[archive_url],
                    archive_member,
                    dest_path,
                )
            elif spec.get("gzip"):
                _download_gzip(spec["url"], dest_path, timeout=timeout)
            else:
                download_url(spec["url"], dest_path, timeout=timeout)
    finally:
        for archive_path in archive_paths.values():
            if os.path.exists(archive_path):
                os.unlink(archive_path)


def _download_archive(url: str, timeout: int = 30) -> str:
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        archive_path = tmp.name
    download_url(url, archive_path, timeout=timeout)
    return archive_path


def _download_gzip(url: str, dest_path: str, timeout: int = 30) -> None:
    gzip_path = f"{dest_path}.gz"
    download_url(url, gzip_path, timeout=timeout)
    try:
        with gzip.open(gzip_path, "rb") as source:
            with tempfile.NamedTemporaryFile(
                delete=False,
                dir=os.path.dirname(dest_path) or None,
            ) as tmp:
                shutil.copyfileobj(source, tmp)
                tmp_path = tmp.name
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(gzip_path):
            os.unlink(gzip_path)


def _missing_required_files_message(
    data_dir: str,
    required_files: Mapping[str, Mapping[str, str]],
    missing: list[str],
    download_error: Exception | None,
) -> str:
    details = []
    for filename in missing:
        spec = required_files[filename]
        path = os.path.join(data_dir, filename)
        parts = [f"{path} (source: {spec['url']}"]
        if spec.get("archive_member"):
            parts.append(f"; extract {spec['archive_member']}")
        if spec.get("prepare"):
            parts.append(f"; {spec['prepare']}")
        parts.append(")")
        details.append("".join(parts))
    message = (
        "The following files were not found: "
        + "; ".join(details)
        + f". Place the required files in the {data_dir} directory."
    )
    if download_error is not None:
        message += f" Automatic download failed: {download_error}."
    return message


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
