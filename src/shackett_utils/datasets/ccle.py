"""
Load CCLE multi-omics and DepMap mutation labels as deposited.

Public Functions
----------------
load_ccle
    Read DepMap and CCLE tables and return a MuData object joined on ModelID.
"""

import os
import re
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
from anndata import AnnData
from mudata import MuData

from shackett_utils.datasets.constants import (
    CCLE_DATA_FILES,
    CCLE_METABOLOMICS_RELEASE,
    CCLE_PROTEOMICS_RELEASE,
    DEPMAP_RELEASE,
)
from shackett_utils.datasets.validate import validate_dataset

_TENPX_SUFFIX = re.compile(r"_TenPx\d+$")
_EXPRESSION_METADATA_COLUMNS = (
    "SequencingID",
    "ModelID",
    "ModelConditionID",
    "IsDefaultEntryForModel",
    "IsDefaultEntryForMC",
)
_PROTEOMICS_METADATA_COLUMNS = (
    "Protein_Id",
    "Gene_Symbol",
    "Description",
    "Group_ID",
    "Uniprot",
    "Uniprot_Acc",
)
_MODEL_OBS_COLUMNS = (
    "ModelID",
    "CellLineName",
    "CCLEName",
    "OncotreeLineage",
    "OncotreePrimaryDisease",
)


def load_ccle(data_dir: str) -> MuData:
    """
    Load CCLE RNA, protein, metabolite, and mutation tables as deposited.

    Joins every modality on DepMap ModelID (``ACH-...``). Lines missing a
    modality are kept. Mutation matrices distinguish lines that were not
    profiled (NaN) from lines with no mutation call (0). Omics values are
    already on a log scale and are not transformed again. The CCLE 2019
    metabolomics table was imputed at source, so missing metabolite values
    are not expected.

    ``damaging`` is a loss-of-function proxy. ``hotspot`` marks recurrent
    mutations and is not a gain-of-function call.

    Parameters
    ----------
    data_dir : str
        Directory containing the pinned DepMap 26Q3 tables, the CCLE 2019
        metabolomics CSV, and the normalized CCLE TMT proteomics matrix.

    Returns
    -------
    MuData
        MuData with transcriptomics, proteomics, metabolomics, and mutations
        modalities. Mutation calls are stored in the ``damaging`` and
        ``hotspot`` layers. ``uns["line_counts"]`` reports lines per modality.
    """
    paths = _get_ccle_paths(data_dir)
    model_obs = _load_model_obs(paths["model"])
    transcriptomics = _load_expression(paths["transcriptomics"], model_obs)
    proteomics, dropped_replicates = _load_proteomics(
        paths["proteomics"],
        model_obs,
    )
    metabolomics = _load_metabolomics(paths["metabolomics"], model_obs)
    mutations = _load_mutations(
        paths["mutations_damaging"],
        paths["mutations_hotspot"],
        model_obs,
    )
    mdata = MuData(
        {
            "transcriptomics": transcriptomics,
            "proteomics": proteomics,
            "metabolomics": metabolomics,
            "mutations": mutations,
        }
    )
    line_counts = {
        modality_name: int(adata.n_obs) for modality_name, adata in mdata.mod.items()
    }
    mdata.uns["line_counts"] = line_counts
    mdata.uns["depmap_release"] = DEPMAP_RELEASE
    mdata.uns["proteomics_release"] = CCLE_PROTEOMICS_RELEASE
    mdata.uns["metabolomics_release"] = CCLE_METABOLOMICS_RELEASE
    mdata.uns["metabolomics_imputed_at_source"] = True
    mdata.uns["proteomics_dropped_replicates"] = dropped_replicates
    validate_dataset(mdata)
    _report_line_counts(line_counts)
    return mdata


def _report_line_counts(line_counts: Dict[str, int]) -> None:
    """
    Print line counts for each loaded CCLE modality.

    Parameters
    ----------
    line_counts : Dict[str, int]
        Mapping from modality name to the number of loaded lines.
    """
    summary = ", ".join(
        f"{modality_name}={count}" for modality_name, count in line_counts.items()
    )
    print(f"CCLE line counts: {summary}")


def _get_ccle_paths(data_dir: str) -> Dict[str, str]:
    """
    Resolve CCLE input paths and validate they exist.

    Parameters
    ----------
    data_dir : str
        Base directory containing the CCLE and DepMap tables.

    Returns
    -------
    Dict[str, str]
        Mapping from table name to file path.

    Raises
    ------
    FileNotFoundError
        If any required file is missing.
    """
    paths = {}
    missing_files = []
    for name, filename in CCLE_DATA_FILES.items():
        path = os.path.join(data_dir, filename)
        if name == "proteomics" and not os.path.isfile(path):
            gzip_path = f"{path}.gz"
            if os.path.isfile(gzip_path):
                path = gzip_path
        if os.path.isfile(path):
            paths[name] = path
        else:
            missing_files.append(os.path.join(data_dir, filename))
    if missing_files:
        raise FileNotFoundError(
            "The following files were not found: "
            f"{missing_files}. Please download {DEPMAP_RELEASE} Model.csv, "
            "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv, "
            "OmicsSomaticMutationsMatrixDamaging.csv, and "
            "OmicsSomaticMutationsMatrixHotspot.csv; CCLE 2019 "
            "CCLE_metabolomics_20190502.csv; and the normalized CCLE TMT "
            f"proteomics matrix protein_quant_current_normalized.csv into the "
            f"{data_dir} directory."
        )
    return paths


def _load_model_obs(model_path: str) -> pd.DataFrame:
    """
    Load DepMap model annotations keyed by ModelID.

    Parameters
    ----------
    model_path : str
        Path to ``Model.csv``.

    Returns
    -------
    pd.DataFrame
        Model annotations indexed by ModelID.
    """
    model = pd.read_csv(model_path, dtype={"ModelID": str})
    required = {"ModelID", "OncotreeLineage"}
    missing = sorted(required - set(model.columns))
    if missing:
        raise ValueError(f"Model.csv is missing required columns: {missing}.")
    model["ModelID"] = model["ModelID"].astype(str)
    if model["ModelID"].duplicated().any():
        raise ValueError("Model.csv has duplicate ModelID values.")
    model = model.set_index("ModelID", drop=False)
    model.index.name = "line_id"
    return model


def _annotate_lines(
    line_ids: Iterable[str],
    model_obs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build line metadata for one modality.

    Parameters
    ----------
    line_ids : Iterable[str]
        ModelIDs present in the modality, in matrix order.
    model_obs : pd.DataFrame
        Model annotations indexed by ModelID.

    Returns
    -------
    pd.DataFrame
        Line metadata indexed by ModelID, including line ID and tissue.
    """
    ordered_ids = pd.Index([str(line_id) for line_id in line_ids], name="line_id")
    if ordered_ids.duplicated().any():
        duplicated = ordered_ids[ordered_ids.duplicated()].unique().tolist()
        raise ValueError(f"CCLE modality has duplicate ModelID values: {duplicated}.")

    obs = pd.DataFrame(index=ordered_ids)
    available = model_obs.reindex(ordered_ids)
    obs["line_id"] = ordered_ids.to_numpy()
    obs["tissue"] = available["OncotreeLineage"].to_numpy()
    for column in _MODEL_OBS_COLUMNS:
        if column in available.columns:
            obs[column] = available[column].to_numpy()
    obs.index.name = "line_id"
    return obs


def _load_expression(path: str, model_obs: pd.DataFrame) -> AnnData:
    """
    Load DepMap log2(TPM+1) expression for default model profiles.

    Parameters
    ----------
    path : str
        Path to ``OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv``.
    model_obs : pd.DataFrame
        Model annotations indexed by ModelID.

    Returns
    -------
    AnnData
        Transcriptomics AnnData indexed by ModelID. Values are unchanged.
    """
    expression = pd.read_csv(path)
    expression = _select_default_expression_rows(expression)
    line_ids = expression["ModelID"].astype(str)
    gene_columns = [
        column
        for column in expression.columns
        if column not in _EXPRESSION_METADATA_COLUMNS
        and not str(column).startswith("Unnamed:")
    ]
    if not gene_columns:
        raise ValueError("Expression table has no gene columns.")
    matrix = expression.loc[:, gene_columns].apply(pd.to_numeric, errors="coerce")
    var = _depmap_gene_var(gene_columns)
    return AnnData(
        X=matrix.to_numpy(dtype=float),
        obs=_annotate_lines(line_ids, model_obs),
        var=var,
    )


def _select_default_expression_rows(expression: pd.DataFrame) -> pd.DataFrame:
    """
    Keep one expression profile per ModelID.

    Parameters
    ----------
    expression : pd.DataFrame
        Raw DepMap expression table.

    Returns
    -------
    pd.DataFrame
        Expression rows with a ``ModelID`` column.
    """
    table = expression.copy()
    if "ModelID" not in table.columns:
        first_column = table.columns[0]
        table = table.rename(columns={first_column: "ModelID"})
    if "IsDefaultEntryForModel" in table.columns:
        default_mask = (
            table["IsDefaultEntryForModel"].astype(str).str.strip().str.lower()
            == "yes"
        )
        table = table.loc[default_mask].copy()
        if table.empty:
            raise ValueError(
                "Expression table has no rows with IsDefaultEntryForModel == Yes."
            )
    if table["ModelID"].duplicated().any():
        raise ValueError("Expression table has duplicate default ModelID values.")
    return table


def _load_proteomics(
    path: str,
    model_obs: pd.DataFrame,
) -> Tuple[AnnData, List[str]]:
    """
    Load normalized CCLE TMT proteomics and map CCLE codes to ModelID.

    Parameters
    ----------
    path : str
        Path to ``protein_quant_current_normalized.csv`` or its gzip copy.
    model_obs : pd.DataFrame
        Model annotations indexed by ModelID.

    Returns
    -------
    Tuple[AnnData, List[str]]
        Proteomics AnnData indexed by ModelID, plus dropped replicate columns.
        Missing detections stay NaN. Values are unchanged log2 ratios.
    """
    proteomics = pd.read_csv(path)
    if "Uniprot_Acc" not in proteomics.columns:
        raise ValueError("Proteomics table is missing Uniprot_Acc.")
    sample_columns = [
        column
        for column in proteomics.columns
        if column not in _PROTEOMICS_METADATA_COLUMNS
        and not str(column).endswith("_Peptides")
    ]
    if not sample_columns:
        raise ValueError("Proteomics table has no cell-line columns.")

    ccle_to_model = _ccle_name_to_model_id(model_obs)
    kept_columns = []
    line_ids = []
    dropped_replicates = []
    seen_models = set()
    unmapped = []
    for column in sample_columns:
        ccle_name = _TENPX_SUFFIX.sub("", str(column))
        model_id = ccle_to_model.get(ccle_name)
        if model_id is None:
            unmapped.append(column)
            continue
        if model_id in seen_models:
            dropped_replicates.append(column)
            continue
        seen_models.add(model_id)
        kept_columns.append(column)
        line_ids.append(model_id)
    if unmapped:
        raise ValueError(
            "Proteomics columns could not be mapped to Model.csv CCLEName: "
            f"{unmapped}."
        )

    accessions = proteomics["Uniprot_Acc"].astype(str)
    if accessions.duplicated().any():
        raise ValueError("Proteomics table has duplicate Uniprot_Acc values.")
    matrix = proteomics.loc[:, kept_columns].apply(pd.to_numeric, errors="coerce")
    var = proteomics.loc[:, [
        column
        for column in _PROTEOMICS_METADATA_COLUMNS
        if column in proteomics.columns
    ]].copy()
    var.index = pd.Index(accessions, name="uniprot")
    adata = AnnData(
        X=matrix.to_numpy(dtype=float).T,
        obs=_annotate_lines(line_ids, model_obs),
        var=var,
    )
    return adata, dropped_replicates


def _ccle_name_to_model_id(model_obs: pd.DataFrame) -> Dict[str, str]:
    """
    Map CCLE names to ModelID.

    Parameters
    ----------
    model_obs : pd.DataFrame
        Model annotations indexed by ModelID.

    Returns
    -------
    Dict[str, str]
        CCLEName to ModelID mapping.
    """
    if "CCLEName" not in model_obs.columns:
        raise ValueError("Model.csv is missing CCLEName, needed to join proteomics.")
    named = model_obs.loc[model_obs["CCLEName"].notna(), ["CCLEName"]].copy()
    named["CCLEName"] = named["CCLEName"].astype(str)
    if named["CCLEName"].duplicated().any():
        raise ValueError("Model.csv has duplicate CCLEName values.")
    return dict(zip(named["CCLEName"], named.index.astype(str)))


def _load_metabolomics(path: str, model_obs: pd.DataFrame) -> AnnData:
    """
    Load CCLE 2019 metabolomics, which was imputed at source.

    Parameters
    ----------
    path : str
        Path to ``CCLE_metabolomics_20190502.csv``.
    model_obs : pd.DataFrame
        Model annotations indexed by ModelID.

    Returns
    -------
    AnnData
        Metabolomics AnnData indexed by ModelID. Values are unchanged.
    """
    metabolomics = pd.read_csv(path)
    if "DepMap_ID" not in metabolomics.columns:
        raise ValueError("Metabolomics table is missing DepMap_ID.")
    line_ids = metabolomics["DepMap_ID"].astype(str)
    metabolite_columns = [
        column
        for column in metabolomics.columns
        if column not in {"CCLE_ID", "DepMap_ID"}
    ]
    if not metabolite_columns:
        raise ValueError("Metabolomics table has no metabolite columns.")
    matrix = metabolomics.loc[:, metabolite_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    var = pd.DataFrame(index=pd.Index(metabolite_columns, name="metabolite"))
    adata = AnnData(
        X=matrix.to_numpy(dtype=float),
        obs=_annotate_lines(line_ids, model_obs),
        var=var,
    )
    adata.uns["imputed_at_source"] = True
    return adata


def _load_mutations(
    damaging_path: str,
    hotspot_path: str,
    model_obs: pd.DataFrame,
) -> AnnData:
    """
    Load DepMap damaging and hotspot mutation matrices.

    Parameters
    ----------
    damaging_path : str
        Path to ``OmicsSomaticMutationsMatrixDamaging.csv``.
    hotspot_path : str
        Path to ``OmicsSomaticMutationsMatrixHotspot.csv``.
    model_obs : pd.DataFrame
        Model annotations indexed by ModelID.

    Returns
    -------
    AnnData
        Mutations AnnData with ``damaging`` and ``hotspot`` layers. Lines or
        genes absent from a matrix stay NaN; profiled negatives stay 0.
    """
    damaging = _read_mutation_matrix(damaging_path)
    hotspot = _read_mutation_matrix(hotspot_path)
    line_ids = list(dict.fromkeys([*damaging.index.tolist(), *hotspot.index.tolist()]))
    gene_ids = list(dict.fromkeys([*damaging.columns.tolist(), *hotspot.columns.tolist()]))
    damaging_aligned = damaging.reindex(index=line_ids, columns=gene_ids)
    hotspot_aligned = hotspot.reindex(index=line_ids, columns=gene_ids)
    var = _depmap_gene_var(gene_ids)
    adata = AnnData(
        X=damaging_aligned.to_numpy(dtype=float),
        obs=_annotate_lines(line_ids, model_obs),
        var=var,
    )
    adata.layers["damaging"] = damaging_aligned.to_numpy(dtype=float)
    adata.layers["hotspot"] = hotspot_aligned.to_numpy(dtype=float)
    return adata


def _read_mutation_matrix(path: str) -> pd.DataFrame:
    """
    Read a DepMap mutation matrix indexed by ModelID.

    Parameters
    ----------
    path : str
        Path to a mutation matrix CSV.

    Returns
    -------
    pd.DataFrame
        Mutation calls indexed by ModelID.
    """
    matrix = pd.read_csv(path)
    if "ModelID" in matrix.columns:
        matrix = matrix.set_index("ModelID")
    else:
        first_column = matrix.columns[0]
        matrix = matrix.rename(columns={first_column: "ModelID"}).set_index("ModelID")
    matrix.index = matrix.index.astype(str)
    matrix.index.name = "line_id"
    if matrix.index.duplicated().any():
        raise ValueError(f"{os.path.basename(path)} has duplicate ModelID values.")
    unnamed = [column for column in matrix.columns if str(column).startswith("Unnamed:")]
    if unnamed:
        matrix = matrix.drop(columns=unnamed)
    return matrix.apply(pd.to_numeric, errors="coerce")


def _depmap_gene_var(gene_columns: Iterable[str]) -> pd.DataFrame:
    """
    Build a gene annotation table from DepMap ``SYMBOL (entrez)`` labels.

    Parameters
    ----------
    gene_columns : Iterable[str]
        Deposited DepMap gene column names.

    Returns
    -------
    pd.DataFrame
        Gene metadata indexed by the deposited label.
    """
    labels = [str(column) for column in gene_columns]
    parsed = [_parse_depmap_gene_label(label) for label in labels]
    var = pd.DataFrame(
        {
            "gene_symbol": [item[0] for item in parsed],
            "entrez_id": [item[1] for item in parsed],
        },
        index=pd.Index(labels, name="depmap_gene"),
    )
    return var


def _parse_depmap_gene_label(label: str) -> Tuple[str, Optional[str]]:
    """
    Split a DepMap gene label into symbol and Entrez ID.

    Parameters
    ----------
    label : str
        Column name such as ``KRAS (3845)``.

    Returns
    -------
    Tuple[str, Optional[str]]
        Gene symbol and Entrez ID, or the original label and None.
    """
    match = re.fullmatch(r"(.+) \((\d+)\)", label)
    if match is None:
        return label, None
    return match.group(1), match.group(2)
