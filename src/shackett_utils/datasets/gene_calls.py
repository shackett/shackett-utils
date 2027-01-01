"""
Per-sample gene calls shared by mutation tables and ranking tools.

Public Classes
--------------
GeneCall
    One gene associated with a sample.
GeneCallSet
    Sample-to-gene calls from one source, stored in MuData ``uns``.
"""

from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel, Field

GENE_CALL_COLUMNS = (
    "sample_id",
    "gene_symbol",
    "gene_id",
    "rank",
    "score",
    "call_types",
    "pipeline",
    "moi",
    "p_value",
)


class GeneCall(BaseModel):
    """
    One gene call for a sample.

    Parameters
    ----------
    gene_symbol : str
        HGNC or deposited gene symbol.
    gene_id : str or None, default=None
        Source identifier, such as an Entrez ID or DepMap gene label.
    rank : int or None, default=None
        Rank from a prioritization tool. Mutation calls leave this unset.
    score : float or None, default=None
        Source score, such as an Exomizer combined score.
    call_types : list of str, default=[]
        Call labels, such as ``damaging`` and ``hotspot``.
    pipeline : str or None, default=None
        Ranking pipeline name when the source has more than one.
    moi : str or None, default=None
        Mode of inheritance from a ranking tool.
    p_value : float or None, default=None
        Source p-value when provided.
    metadata : dict, default={}
        Extra source fields that do not fit the shared columns.
    """

    gene_symbol: str
    gene_id: Optional[str] = None
    rank: Optional[int] = None
    score: Optional[float] = None
    call_types: List[str] = Field(default_factory=list)
    pipeline: Optional[str] = None
    moi: Optional[str] = None
    p_value: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GeneCallSet(BaseModel):
    """
    Gene calls for every sample from one source.

    Parameters
    ----------
    source : str
        Call source, such as ``depmap_mutations`` or ``exomizer``.
    release : str or None, default=None
        Source release or file label.
    samples : dict
        Sample ID to the gene calls for that sample.
    """

    source: str
    release: Optional[str] = None
    samples: Dict[str, List[GeneCall]] = Field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        """
        Return one row per sample-gene call.

        Returns
        -------
        pd.DataFrame
            Shared call table with ``GENE_CALL_COLUMNS``.
        """
        rows = []
        for sample_id, calls in self.samples.items():
            for call in calls:
                rows.append(
                    {
                        "sample_id": str(sample_id),
                        "gene_symbol": call.gene_symbol,
                        "gene_id": call.gene_id,
                        "rank": call.rank,
                        "score": call.score,
                        "call_types": ",".join(call.call_types),
                        "pipeline": call.pipeline,
                        "moi": call.moi,
                        "p_value": call.p_value,
                    }
                )
        table = pd.DataFrame(rows, columns=list(GENE_CALL_COLUMNS))
        string_columns = (
            "sample_id",
            "gene_symbol",
            "gene_id",
            "call_types",
            "pipeline",
            "moi",
        )
        for column in string_columns:
            table[column] = table[column].fillna("").astype(str)
        table["rank"] = pd.to_numeric(table["rank"], errors="coerce")
        table["score"] = pd.to_numeric(table["score"], errors="coerce")
        table["p_value"] = pd.to_numeric(table["p_value"], errors="coerce")
        return table

    def to_uns(self) -> Dict[str, Any]:
        """
        Return a MuData-serializable dictionary.

        Returns
        -------
        Dict[str, Any]
            ``source``, ``release``, profiled ``sample_ids``, and the
            shared call ``table``.
        """
        return {
            "source": self.source,
            "release": self.release,
            "sample_ids": [str(sample_id) for sample_id in self.samples],
            "table": self.to_frame(),
        }

    @classmethod
    def from_uns(cls, gene_calls: Dict[str, Any]) -> "GeneCallSet":
        """
        Rebuild a call set from ``uns["gene_calls"]``.

        Parameters
        ----------
        gene_calls : dict
            Object written by ``to_uns()``.

        Returns
        -------
        GeneCallSet
            Sample-to-gene calls from the stored table.
        """
        samples: Dict[str, List[GeneCall]] = {
            str(sample_id): [] for sample_id in gene_calls.get("sample_ids", [])
        }
        table = gene_calls["table"]
        for row in table.to_dict(orient="records"):
            sample_id = str(row["sample_id"])
            call_types = [
                call_type
                for call_type in str(row.get("call_types") or "").split(",")
                if call_type
            ]
            samples.setdefault(sample_id, []).append(
                GeneCall(
                    gene_symbol=str(row["gene_symbol"]),
                    gene_id=_optional_str(row.get("gene_id")),
                    rank=_optional_int(row.get("rank")),
                    score=_optional_float(row.get("score")),
                    call_types=call_types,
                    pipeline=_optional_str(row.get("pipeline")),
                    moi=_optional_str(row.get("moi")),
                    p_value=_optional_float(row.get("p_value")),
                )
            )
        return cls(
            source=str(gene_calls["source"]),
            release=_optional_str(gene_calls.get("release")),
            samples=samples,
        )


def _optional_str(value) -> Optional[str]:
    if value is None or pd.isna(value) or str(value) == "":
        return None
    return str(value)


def _optional_int(value) -> Optional[int]:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _optional_float(value) -> Optional[float]:
    if value is None or pd.isna(value):
        return None
    return float(value)
