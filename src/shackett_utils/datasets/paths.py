"""Default dataset directory helpers."""

from pathlib import Path
from typing import Optional, Union

from shackett_utils.datasets.constants import (
    DEFAULT_DATASETS_DIR,
    STUDY_DIR_NAMES,
)


def resolve_datasets_dir(
    datasets_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Return the root directory used to organize downloaded studies.

    Parameters
    ----------
    datasets_dir : str, Path, or None, default=None
        Root directory. ``None`` uses
        ``~/Desktop/DATA/shackett_datasets``.

    Returns
    -------
    Path
        Expanded dataset root.
    """
    if datasets_dir is None:
        return DEFAULT_DATASETS_DIR
    return Path(datasets_dir).expanduser()


def resolve_study_dir(
    study_name: str,
    data_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Return the directory for one study.

    Parameters
    ----------
    study_name : str
        One of ``forny``, ``correia``, ``kopajtich``, or ``ccle``.
    data_dir : str, Path, or None, default=None
        Study directory. ``None`` uses
        ``~/Desktop/DATA/shackett_datasets/<study>``.

    Returns
    -------
    Path
        Study directory.
    """
    if data_dir is None:
        return DEFAULT_DATASETS_DIR / STUDY_DIR_NAMES[study_name]
    return Path(data_dir).expanduser()
