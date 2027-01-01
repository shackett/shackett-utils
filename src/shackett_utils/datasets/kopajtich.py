"""
Load the Kopajtich et al. 2021 fibroblast TMT proteomics and RNA dataset.

Public Functions
----------------
load_kopajtich
    Read Zenodo tables and return deposited RNA counts and TMT intensities.
normalize_kopajtich
    Add Kopajtich normalized layers and drop TMT bridge channels.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
from anndata import AnnData
from mudata import MuData

from shackett_utils.datasets.constants import (
    KOPAJTICH_BRIDGE_PATTERN,
    KOPAJTICH_DATA_FILES,
    KOPAJTICH_DIAGNOSED_CATEGORIES,
    KOPAJTICH_REQUIRED_FILES,
    KOPAJTICH_RNA_PROTOCOL_FILE,
    KOPAJTICH_VUS_CATEGORIES,
)
from shackett_utils.datasets.paths import resolve_study_dir
from shackett_utils.datasets.validate import (
    ensure_required_files,
    validate_dataset,
)

_BRIDGE_PATTERN = re.compile(KOPAJTICH_BRIDGE_PATTERN)
_ENSEMBL_GENE_PATTERN = re.compile(r"^(ENSG\d+)")
_PAR_Y_SUFFIX = "_PAR_Y"
_RNA_PROTOCOL_PATH = os.path.join(
    os.path.dirname(__file__),
    "data",
    KOPAJTICH_RNA_PROTOCOL_FILE,
)


def load_kopajtich(data_dir: Optional[Union[str, Path]] = None) -> MuData:
    """
    Load the Kopajtich 2021 dataset with values as deposited.

    Keeps samples flagged for the proteomics paper, plus the TMT bridge
    channels used for later batch correction. Protein zeros become NaN.
    Adds RNA protocol labels recovered by matching deposited counts to the
    Yepez/DROP strand-split fibroblast recounts. Does not impute,
    log-transform, or bridge-normalize.

    Parameters
    ----------
    data_dir : str, Path, or None, default=None
        Directory containing the Zenodo tables. ``None`` uses
        ``~/Desktop/DATA/shackett_datasets/kopajtich``. Missing tables
        are downloaded by ``download_kopajtich()``.

    Returns
    -------
    MuData
        MuData with transcriptomics and proteomics modalities. Proteomics
        keeps deposited UniProt IDs, and includes bridge channels marked
        ``is_bridge`` for ``normalize_kopajtich()``. Sample metadata includes
        ``strand_specific`` and ``drop_rna_id``; samples without RNA stay NA.
    """
    data_dir = str(resolve_study_dir("kopajtich", data_dir))
    inputs = _load_kopajtich_inputs(_get_kopajtich_paths(data_dir))
    sample_obs = _build_kopajtich_obs(inputs["annotation"])
    proteomics = _load_kopajtich_proteomics(
        inputs["proteomics"],
        sample_obs,
    )
    transcriptomics = _load_kopajtich_transcriptomics(
        inputs["transcriptomics"],
        sample_obs,
    )
    mdata = MuData(
        {
            "transcriptomics": transcriptomics,
            "proteomics": proteomics,
        }
    )
    validate_dataset(mdata)
    return mdata


def normalize_kopajtich(mdata: MuData) -> MuData:
    """
    Add Kopajtich normalized layers and leave deposited values in ``.X``.

    Proteomics values are loading-corrected, converted to a log2 ratio
    against the mean of the batch's two bridge channels, and the bridges
    are then dropped. RNA counts are size-factor normalized and log2
    transformed. TMT batch is not fit as a covariate.

    Parameters
    ----------
    mdata : MuData
        MuData returned by ``load_kopajtich()``.

    Returns
    -------
    MuData
        The same object with normalized layers. Bridge samples and
        ``is_bridge`` are removed from proteomics.
    """
    proteomics = mdata["proteomics"]
    proteomics.layers["bridge_ratio"] = _bridge_ratio_layer(proteomics)
    _drop_kopajtich_bridges(mdata)

    transcriptomics = mdata["transcriptomics"]
    transcriptomics.layers["log2_normalized"] = _rna_log2_size_factor_layer(
        transcriptomics
    )
    mdata.update()
    return mdata


def _get_kopajtich_paths(data_dir: str) -> Dict[str, str]:
    """
    Resolve Kopajtich input paths and validate they exist.

    Parameters
    ----------
    data_dir : str
        Base directory containing the Zenodo tables.

    Returns
    -------
    Dict[str, str]
        Mapping from table name to file path.

    Raises
    ------
    FileNotFoundError
        If any required file is missing.
    """
    ensure_required_files(data_dir, KOPAJTICH_REQUIRED_FILES)
    return {
        "annotation": os.path.join(data_dir, KOPAJTICH_DATA_FILES["annotation"]),
        "proteomics": os.path.join(data_dir, KOPAJTICH_DATA_FILES["proteomics"]),
        "transcriptomics": os.path.join(
            data_dir, KOPAJTICH_DATA_FILES["transcriptomics"]
        ),
    }


def _load_kopajtich_inputs(paths: Dict[str, str]) -> Dict[str, pd.DataFrame]:
    """
    Read Kopajtich Zenodo tables.

    Parameters
    ----------
    paths : Dict[str, str]
        Mapping from table name to file path.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Annotation, proteomics, and transcriptomics tables.
    """
    return {
        name: pd.read_csv(path, sep="\t")
        for name, path in paths.items()
    }


def _build_kopajtich_obs(annotation: pd.DataFrame) -> pd.DataFrame:
    """
    Build sample metadata for paper samples and TMT bridges.

    ``OM75219_2`` is a second run of the same person as ``OM75219_1`` and is
    excluded because it is not flagged for the proteomics paper.

    Parameters
    ----------
    annotation : pd.DataFrame
        ``proteomics_annotation.tsv``.

    Returns
    -------
    pd.DataFrame
        Sample metadata indexed by SAMPLE_ID.
    """
    annotated = annotation.copy()
    annotated["SAMPLE_ID"] = annotated["SAMPLE_ID"].astype(str)
    annotated["is_bridge"] = annotated["SAMPLE_ID"].map(
        lambda sample_id: bool(_BRIDGE_PATTERN.fullmatch(sample_id))
    )
    keep = annotated["USE_FOR_PROTEOMICS_PAPER"].astype(bool) | annotated[
        "is_bridge"
    ]
    sample_obs = annotated.loc[keep].copy()
    sample_obs = sample_obs.drop_duplicates(subset=["SAMPLE_ID"], keep="first")
    sample_obs = sample_obs.set_index("SAMPLE_ID")
    sample_obs["tmt_batch"] = sample_obs["PROTEOMICS_BATCH"]
    sample_obs["is_control"] = sample_obs["KNOWN_MUTATION"].eq("CONTROL") | (
        sample_obs["AFFECTED"].eq(0) & ~sample_obs["is_bridge"]
    )
    sample_obs["causal_gene"] = sample_obs["KNOWN_MUTATION"].map(_clean_causal_gene)
    sample_obs.loc[sample_obs["is_control"] | sample_obs["is_bridge"], "causal_gene"] = (
        pd.NA
    )
    sample_obs["truth_tier"] = [
        _truth_tier(category, is_control, is_bridge)
        for category, is_control, is_bridge in zip(
            sample_obs["CATEGORY"],
            sample_obs["is_control"],
            sample_obs["is_bridge"],
        )
    ]
    sample_obs = sample_obs.join(_load_kopajtich_rna_protocol(), how="left")
    sample_obs.index.name = "sample_id"
    return sample_obs


def _load_kopajtich_rna_protocol() -> pd.DataFrame:
    """
    Load the recovered OM-to-RNA-protocol map.

    Strand is absent from the Kopajtich Zenodo annotation. The map was built
    by matching each deposited count profile to the Yepez/DROP non-strand and
    strand-specific fibroblast recounts.

    Returns
    -------
    pd.DataFrame
        ``strand_specific`` and ``drop_rna_id`` indexed by SAMPLE_ID.
    """
    protocol = pd.read_csv(_RNA_PROTOCOL_PATH, sep="\t")
    protocol["SAMPLE_ID"] = protocol["SAMPLE_ID"].astype(str)
    protocol["strand_specific"] = protocol["strand_specific"].astype("boolean")
    protocol["drop_rna_id"] = protocol["drop_rna_id"].astype(str)
    if protocol["SAMPLE_ID"].duplicated().any():
        raise ValueError("Kopajtich RNA protocol table has duplicate sample IDs.")
    if protocol["drop_rna_id"].duplicated().any():
        raise ValueError("Kopajtich RNA protocol table has duplicate DROP RNA IDs.")
    return protocol.set_index("SAMPLE_ID")[["strand_specific", "drop_rna_id"]]


def _clean_causal_gene(gene_label: Any) -> Any:
    """
    Normalize a Kopajtich causal gene label.

    Parameters
    ----------
    gene_label : Any
        ``KNOWN_MUTATION`` value.

    Returns
    -------
    Any
        HGNC symbol, or NA for controls and missing genes.
    """
    if pd.isna(gene_label):
        return pd.NA
    gene = str(gene_label).strip()
    if gene == "" or gene.upper() == "CONTROL":
        return pd.NA
    return gene


def _truth_tier(category: Any, is_control: bool, is_bridge: bool) -> str:
    """
    Map Kopajtich diagnosis categories onto the causal-gene truth tiers.

    Parameters
    ----------
    category : Any
        Annotation ``CATEGORY`` value.
    is_control : bool
        Whether the sample is a healthy control.
    is_bridge : bool
        Whether the sample is a TMT bridge channel.

    Returns
    -------
    str
        One of ``diagnosed``, ``vus``, ``omics_derived``, or ``none``.
    """
    if is_control or is_bridge or pd.isna(category):
        return "none"
    category_label = str(category).strip()
    if category_label in KOPAJTICH_DIAGNOSED_CATEGORIES:
        return "diagnosed"
    if category_label in KOPAJTICH_VUS_CATEGORIES:
        return "vus"
    if category_label == "III":
        return "omics_derived"
    return "none"


def _load_kopajtich_proteomics(
    proteomics_df: pd.DataFrame,
    sample_obs: pd.DataFrame,
) -> AnnData:
    """
    Build proteomics AnnData from the UniProt TMT matrix.

    Parameters
    ----------
    proteomics_df : pd.DataFrame
        ``proteingroups_not_normalized.tsv``.
    sample_obs : pd.DataFrame
        Sample metadata indexed by sample_id.

    Returns
    -------
    AnnData
        Proteomics AnnData indexed by deposited UniProt ID. Zeros are
        stored as NaN.
    """
    sample_ids = [
        sample_id
        for sample_id in sample_obs.index
        if sample_id in proteomics_df.columns
    ]
    missing_samples = [
        sample_id
        for sample_id in sample_obs.index
        if sample_id not in proteomics_df.columns
    ]
    if missing_samples:
        raise ValueError(
            "Kopajtich proteomics matrix is missing annotated samples: "
            f"{missing_samples}."
        )

    intensity_df = proteomics_df.loc[:, ["UNIPROT_ID"] + sample_ids].copy()
    intensity_df["UNIPROT_ID"] = intensity_df["UNIPROT_ID"].astype(str)
    if intensity_df["UNIPROT_ID"].duplicated().any():
        raise ValueError("Kopajtich proteomics matrix has duplicate UniProt IDs.")
    intensity_df[sample_ids] = intensity_df[sample_ids].apply(
        pd.to_numeric, errors="coerce"
    )
    intensity_df[sample_ids] = intensity_df[sample_ids].mask(
        intensity_df[sample_ids].eq(0)
    )

    var = pd.DataFrame(index=pd.Index(intensity_df["UNIPROT_ID"], name="uniprot"))
    adata = AnnData(
        X=intensity_df.loc[:, sample_ids].to_numpy(dtype=float).T,
        obs=sample_obs.loc[sample_ids].copy(),
        var=var,
    )
    return adata


def _load_kopajtich_transcriptomics(
    counts_df: pd.DataFrame,
    sample_obs: pd.DataFrame,
) -> AnnData:
    """
    Build transcriptomics AnnData from RNA-seq counts.

    Parameters
    ----------
    counts_df : pd.DataFrame
        ``raw_counts.tsv``.
    sample_obs : pd.DataFrame
        Sample metadata indexed by sample_id.

    Returns
    -------
    AnnData
        RNA AnnData indexed by Ensembl gene ID without version suffixes.
        Pseudoautosomal ``_PAR_Y`` duplicates are dropped.
    """
    sample_ids = [
        sample_id
        for sample_id in sample_obs.index
        if sample_id in counts_df.columns
    ]
    counts = counts_df.copy()
    counts["gene_id"] = counts["gene_id"].astype(str)
    counts = counts.loc[~counts["gene_id"].str.endswith(_PAR_Y_SUFFIX)].copy()
    ensembl_ids = counts["gene_id"].map(_strip_ensembl_gene_id)
    if ensembl_ids.isna().any():
        raise ValueError("Kopajtich RNA table has unrecognized gene IDs.")
    if ensembl_ids.duplicated().any():
        raise ValueError("Kopajtich RNA table has duplicate Ensembl gene IDs.")

    count_matrix = counts.loc[:, sample_ids].apply(pd.to_numeric, errors="coerce")
    var = pd.DataFrame(
        {"gene_id": counts["gene_id"].to_numpy()},
        index=pd.Index(ensembl_ids, name="ensembl_gene"),
    )
    rna_obs = sample_obs.loc[sample_ids].copy()
    rna_obs["is_bridge"] = False
    adata = AnnData(
        X=count_matrix.to_numpy(dtype=float).T,
        obs=rna_obs,
        var=var,
    )
    return adata


def _strip_ensembl_gene_id(gene_id: str) -> Any:
    """
    Strip version and annotation suffixes from a Kopajtich RNA gene ID.

    Parameters
    ----------
    gene_id : str
        Deposited gene ID, for example ``ENSG00000000003.14_2``.

    Returns
    -------
    Any
        Ensembl gene ID, or NA if the ID is not recognized.
    """
    match = _ENSEMBL_GENE_PATTERN.match(gene_id)
    if match is None:
        return pd.NA
    return match.group(1)


def _bridge_ratio_layer(adata: AnnData) -> np.ndarray:
    """
    Loading-correct proteomics intensities and take the bridge log2 ratio.

    Parameters
    ----------
    adata : AnnData
        Proteomics AnnData that still contains bridge channels.

    Returns
    -------
    np.ndarray
        Log2 ratios with the same shape as ``adata.X``.
    """
    values = np.asarray(adata.X, dtype=float)
    loading_corrected = _correct_sample_loading(values)
    log_values = np.log2(loading_corrected)
    ratios = np.full_like(log_values, np.nan, dtype=float)
    batches = adata.obs["tmt_batch"]
    is_bridge = adata.obs["is_bridge"].astype(bool)
    for batch in batches.unique():
        batch_mask = batches.eq(batch).to_numpy()
        bridge_mask = batch_mask & is_bridge.to_numpy()
        if bridge_mask.sum() != 2:
            raise ValueError(
                f"Kopajtich TMT batch {batch} does not have two bridge channels."
            )
        bridge_values = log_values[bridge_mask]
        bridge_mean = np.full(bridge_values.shape[1], np.nan, dtype=float)
        detected = ~np.all(np.isnan(bridge_values), axis=0)
        if np.any(detected):
            bridge_mean[detected] = np.nanmean(
                bridge_values[:, detected], axis=0
            )
        ratios[batch_mask] = log_values[batch_mask] - bridge_mean
    return ratios


def _correct_sample_loading(values: np.ndarray) -> np.ndarray:
    """
    Scale each sample so detected-protein medians match.

    Parameters
    ----------
    values : np.ndarray
        Samples-by-proteins intensity matrix.

    Returns
    -------
    np.ndarray
        Loading-corrected intensities.
    """
    sample_medians = np.nanmedian(values, axis=1, keepdims=True)
    target = np.nanmedian(sample_medians)
    return values / sample_medians * target


def _rna_log2_size_factor_layer(adata: AnnData) -> np.ndarray:
    """
    Size-factor normalize RNA counts and log2-transform them.

    Parameters
    ----------
    adata : AnnData
        Transcriptomics AnnData with deposited counts in ``.X``.

    Returns
    -------
    np.ndarray
        Log2 size-factor-normalized counts.
    """
    counts = np.asarray(adata.X, dtype=float)
    size_factors = _deseq_size_factors(counts)
    normalized = counts / size_factors[:, None]
    return np.log2(normalized + 1.0)


def _deseq_size_factors(counts: np.ndarray) -> np.ndarray:
    """
    Compute DESeq-style median-of-ratios size factors.

    Parameters
    ----------
    counts : np.ndarray
        Samples-by-genes count matrix.

    Returns
    -------
    np.ndarray
        Size factor for each sample.
    """
    positive = np.all(counts > 0, axis=0)
    if not np.any(positive):
        library_sizes = counts.sum(axis=1)
        return library_sizes / np.median(library_sizes)
    log_counts = np.log(counts[:, positive])
    geometric_means = np.exp(np.mean(log_counts, axis=0))
    ratios = counts[:, positive] / geometric_means
    size_factors = np.median(ratios, axis=1)
    return size_factors / np.median(size_factors)


def _drop_kopajtich_bridges(mdata: MuData) -> None:
    """
    Remove TMT bridge channels after bridge-ratio normalization.

    Parameters
    ----------
    mdata : MuData
        Kopajtich MuData whose proteomics modality still contains bridges.
    """
    proteomics = mdata["proteomics"]
    keep = ~proteomics.obs["is_bridge"].astype(bool)
    kept = proteomics[keep].copy()
    kept.obs = kept.obs.drop(columns=["is_bridge"])
    mdata.mod["proteomics"] = kept
    if "is_bridge" in mdata["transcriptomics"].obs.columns:
        mdata["transcriptomics"].obs = mdata["transcriptomics"].obs.drop(
            columns=["is_bridge"]
        )
