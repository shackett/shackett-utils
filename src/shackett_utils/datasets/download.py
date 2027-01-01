"""
Download genetic-anchored study files into the default dataset layout.

Public Functions
----------------
download_forny
    Download Forny supplemental files into ``shackett_datasets/forny``.
download_correia
    Download Correia supplemental files into ``shackett_datasets/correia``.
download_kopajtich
    Download and extract Kopajtich tables into ``shackett_datasets/kopajtich``.
download_ccle
    Download CCLE and DepMap tables into ``shackett_datasets/ccle``.
download_genetic_anchored_omics_datasets
    Download all three studies into the default dataset root.
"""

import os
import shutil
from pathlib import Path
from typing import Dict, Optional, Union

from shackett_utils.datasets.constants import (
    CCLE_REQUIRED_FILES,
    CORREIA_REQUIRED_FILES,
    FORNY_CAUSAL_GENE_FILE,
    FORNY_DOWNLOAD_FILES,
    KOPAJTICH_REQUIRED_FILES,
    STUDY_DIR_NAMES,
)
from shackett_utils.datasets.paths import resolve_datasets_dir
from shackett_utils.datasets.validate import ensure_required_files

_PACKAGED_FORNY_CAUSAL_GENES = os.path.join(
    os.path.dirname(__file__),
    "data",
    FORNY_CAUSAL_GENE_FILE,
)


def download_forny(
    datasets_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Download Forny supplemental files into the default study directory.

    Parameters
    ----------
    datasets_dir : str, Path, or None, default=None
        Dataset root. Files are written to ``<datasets_dir>/forny``.
        ``None`` uses ``~/Desktop/DATA/shackett_datasets``.

    Returns
    -------
    Path
        Forny study directory.
    """
    study_dir = resolve_datasets_dir(datasets_dir) / STUDY_DIR_NAMES["forny"]
    ensure_required_files(str(study_dir), FORNY_DOWNLOAD_FILES)
    install_packaged_forny_causal_genes(study_dir)
    return study_dir


def download_correia(
    datasets_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Download Correia supplemental files into the default study directory.

    Parameters
    ----------
    datasets_dir : str, Path, or None, default=None
        Dataset root. Files are written to ``<datasets_dir>/correia``.
        ``None`` uses ``~/Desktop/DATA/shackett_datasets``.

    Returns
    -------
    Path
        Correia study directory.
    """
    study_dir = resolve_datasets_dir(datasets_dir) / STUDY_DIR_NAMES["correia"]
    ensure_required_files(str(study_dir), CORREIA_REQUIRED_FILES)
    return study_dir


def download_kopajtich(
    datasets_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Download and extract Kopajtich tables into the default study directory.

    Parameters
    ----------
    datasets_dir : str, Path, or None, default=None
        Dataset root. Files are written to ``<datasets_dir>/kopajtich``.
        ``None`` uses ``~/Desktop/DATA/shackett_datasets``.

    Returns
    -------
    Path
        Kopajtich study directory.
    """
    study_dir = (
        resolve_datasets_dir(datasets_dir) / STUDY_DIR_NAMES["kopajtich"]
    )
    ensure_required_files(str(study_dir), KOPAJTICH_REQUIRED_FILES)
    return study_dir


def download_ccle(
    datasets_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Download CCLE and DepMap tables into the default study directory.

    DepMap Public 26Q3 portal downloads require a browser verification
    step, so those files must already be present. Proteomics and
    metabolomics are downloaded from the current public CCLE files.

    Parameters
    ----------
    datasets_dir : str, Path, or None, default=None
        Dataset root. Files are written to ``<datasets_dir>/ccle``.
        ``None`` uses ``~/Desktop/DATA/shackett_datasets``.

    Returns
    -------
    Path
        CCLE study directory.
    """
    study_dir = resolve_datasets_dir(datasets_dir) / STUDY_DIR_NAMES["ccle"]
    required_files = dict(CCLE_REQUIRED_FILES)
    proteomics_gz = study_dir / "protein_quant_current_normalized.csv.gz"
    if proteomics_gz.is_file():
        required_files.pop("protein_quant_current_normalized.csv", None)
    ensure_required_files(str(study_dir), required_files)
    return study_dir


def download_genetic_anchored_omics_datasets(
    datasets_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """
    Download Forny, Correia, and Kopajtich into the default dataset layout.

    Parameters
    ----------
    datasets_dir : str, Path, or None, default=None
        Dataset root. ``None`` uses ``~/Desktop/DATA/shackett_datasets``.

    Returns
    -------
    Dict[str, Path]
        Study directories keyed by study name.
    """
    return {
        "forny": download_forny(datasets_dir),
        "correia": download_correia(datasets_dir),
        "kopajtich": download_kopajtich(datasets_dir),
    }


def install_packaged_forny_causal_genes(
    study_dir: Union[str, Path],
) -> None:
    """
    Copy the packaged Forny Supplementary Table 1 CSV into ``study_dir``.

    Parameters
    ----------
    study_dir : str or Path
        Forny study directory.
    """
    study_dir = Path(study_dir)
    dest_path = study_dir / FORNY_CAUSAL_GENE_FILE
    if dest_path.is_file():
        return
    study_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_PACKAGED_FORNY_CAUSAL_GENES, dest_path)
