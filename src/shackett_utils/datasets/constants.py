"""Constants for dataset loaders."""

from pathlib import Path

DEFAULT_DATASETS_DIR = Path("~/Desktop/DATA/shackett_datasets").expanduser()
STUDY_DIR_NAMES = {
    "forny": "forny",
    "correia": "correia",
    "kopajtich": "kopajtich",
}

FORNY_SUPPLEMENTAL_DATA_FILES = {
    "transcriptomics": {
        "file": "42255_2022_720_MOESM3_ESM.xlsx",
        "sheet": "Source Data transcriptomics",
    },
    "proteomics": {
        "file": "42255_2022_720_MOESM3_ESM.xlsx",
        "sheet": "Source Data proteomics",
    },
    "phenotypes": {"file": "42255_2022_720_MOESM4_ESM.xlsx", "sheet": 0},
}

FORNY_CAUSAL_GENE_FILE = "42255_2022_720_MOESM1_ESM_sup_tab1.csv"
FORNY_MOESM1_PDF = "42255_2022_720_MOESM1_ESM.pdf"
FORNY_MOESM3_URL = (
    "https://static-content.springer.com/esm/"
    "art%3A10.1038%2Fs42255-022-00720-8/MediaObjects/"
    "42255_2022_720_MOESM3_ESM.xlsx"
)
FORNY_MOESM4_URL = (
    "https://static-content.springer.com/esm/"
    "art%3A10.1038%2Fs42255-022-00720-8/MediaObjects/"
    "42255_2022_720_MOESM4_ESM.xlsx"
)
FORNY_CAUSAL_GENE_URL = (
    "https://static-content.springer.com/esm/"
    "art%3A10.1038%2Fs42255-022-00720-8/MediaObjects/"
    "42255_2022_720_MOESM1_ESM.pdf"
)
FORNY_REQUIRED_FILES = {
    "42255_2022_720_MOESM3_ESM.xlsx": {
        "url": FORNY_MOESM3_URL,
    },
    "42255_2022_720_MOESM4_ESM.xlsx": {
        "url": FORNY_MOESM4_URL,
    },
    FORNY_CAUSAL_GENE_FILE: {
        "url": FORNY_CAUSAL_GENE_URL,
        "prepare": (
            "Install the packaged Supplementary Table 1 CSV, or extract "
            "it from the MOESM1 PDF"
        ),
    },
}
FORNY_DOWNLOAD_FILES = {
    "42255_2022_720_MOESM3_ESM.xlsx": {
        "url": FORNY_MOESM3_URL,
    },
    "42255_2022_720_MOESM4_ESM.xlsx": {
        "url": FORNY_MOESM4_URL,
    },
    FORNY_MOESM1_PDF: {
        "url": FORNY_CAUSAL_GENE_URL,
    },
}

FORNY_PROTEOMICS_FILE_NAMES_URL = (
    "https://github.com/user-attachments/files/20616164/"
    "202502_PHRT-5_MMA_Sample-annotation.txt"
)

CORREIA_SUPPLEMENTAL_DATA_FILES = {
    "patients": {
        "file": "jci.insight.178645.sdd1.xlsx",
        "sheet": "Data File 1",
    },
    "proteomics": {
        "file": "jci.insight.178645.sdd2.xlsx",
        "sheet": "Data File 2",
    },
}
# JCI /sd/N pages are HTML previews. These CloudFront URLs are the workbooks.
CORREIA_SDD1_URL = (
    "https://df6sxcketz7bb.cloudfront.net/manuscripts/178000/178645/"
    "jci.insight.178645.sdd1.xlsx"
)
CORREIA_SDD2_URL = (
    "https://df6sxcketz7bb.cloudfront.net/manuscripts/178000/178645/"
    "jci.insight.178645.sdd2.xlsx"
)
CORREIA_REQUIRED_FILES = {
    "jci.insight.178645.sdd1.xlsx": {
        "url": CORREIA_SDD1_URL,
    },
    "jci.insight.178645.sdd2.xlsx": {
        "url": CORREIA_SDD2_URL,
    },
}

KOPAJTICH_DATA_FILES = {
    "annotation": "proteomics_annotation.tsv",
    "proteomics": "proteingroups_not_normalized.tsv",
    "transcriptomics": "raw_counts.tsv",
}
KOPAJTICH_RNA_PROTOCOL_FILE = "kopajtich_rna_protocol.tsv"
KOPAJTICH_ZENODO_URL = "https://zenodo.org/records/4501904"
KOPAJTICH_RAW_DATA_URL = (
    "https://zenodo.org/records/4501904/files/raw_data.zip?download=1"
)
KOPAJTICH_REQUIRED_FILES = {
    "proteomics_annotation.tsv": {
        "url": KOPAJTICH_RAW_DATA_URL,
        "archive_member": "raw_data/proteomics_annotation.tsv",
    },
    "proteingroups_not_normalized.tsv": {
        "url": KOPAJTICH_RAW_DATA_URL,
        "archive_member": "raw_data/proteingroups_not_normalized.tsv",
    },
    "raw_counts.tsv": {
        "url": KOPAJTICH_RAW_DATA_URL,
        "archive_member": "raw_data/raw_counts.tsv",
    },
}

KOPAJTICH_BRIDGE_PATTERN = r"^PS[12]\.\d+$"
KOPAJTICH_VUS_CATEGORIES = ("IIa", "IIb", "IIc")
KOPAJTICH_DIAGNOSED_CATEGORIES = ("I", "I.m")

DEPMAP_RELEASE = "DepMap Public 26Q3"
CCLE_PROTEOMICS_RELEASE = "2020"
CCLE_METABOLOMICS_RELEASE = "CCLE 2019"

CCLE_DATA_FILES = {
    "model": "Model.csv",
    "transcriptomics": "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv",
    "proteomics": "protein_quant_current_normalized.csv",
    "metabolomics": "CCLE_metabolomics_20190502.csv",
    "mutations_damaging": "OmicsSomaticMutationsMatrixDamaging.csv",
    "mutations_hotspot": "OmicsSomaticMutationsMatrixHotspot.csv",
}

CAUSAL_GENE_CONTRACT_OBS_COLUMNS = (
    "causal_gene",
    "truth_tier",
    "is_control",
)

TRUTH_TIERS = (
    "diagnosed",
    "vus",
    "omics_derived",
    "none",
)
