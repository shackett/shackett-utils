"""Constants for dataset loaders."""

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

KOPAJTICH_DATA_FILES = {
    "annotation": "proteomics_annotation.tsv",
    "proteomics": "proteingroups_not_normalized.tsv",
    "transcriptomics": "raw_counts.tsv",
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
