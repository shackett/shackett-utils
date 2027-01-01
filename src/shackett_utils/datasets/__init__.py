"""
Dataset loaders that return values as deposited.
"""

from shackett_utils.datasets.ccle import load_ccle
from shackett_utils.datasets.correia import load_correia, normalize_correia
from shackett_utils.datasets.download import (
    download_ccle,
    download_correia,
    download_forny,
    download_genetic_anchored_omics_datasets,
    download_kopajtich,
)
from shackett_utils.datasets.gene_calls import GeneCall, GeneCallSet
from shackett_utils.datasets.forny import load_forny, normalize_forny
from shackett_utils.datasets.genetic_anchored import (
    load_genetic_anchored_omics_datasets,
)
from shackett_utils.datasets.kopajtich import load_kopajtich, normalize_kopajtich
from shackett_utils.datasets.validate import (
    validate_causal_gene_contract,
    validate_dataset,
)

__all__ = [
    "GeneCall",
    "GeneCallSet",
    "download_ccle",
    "download_correia",
    "download_forny",
    "download_genetic_anchored_omics_datasets",
    "download_kopajtich",
    "load_ccle",
    "load_correia",
    "load_forny",
    "load_genetic_anchored_omics_datasets",
    "load_kopajtich",
    "normalize_correia",
    "normalize_forny",
    "normalize_kopajtich",
    "validate_causal_gene_contract",
    "validate_dataset",
]
