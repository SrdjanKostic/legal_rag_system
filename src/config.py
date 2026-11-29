from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "knowledge_base"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"

# Key is the PDF filename without extension (data/raw/<key>.pdf).
# Date is the latest amendment date in the consolidated text from the PDF header.
LAWS = {
    "zakon_o_alternativnim_investicionim_fondovima": {
        "naziv": "Zakon o alternativnim investicionim fondovima",
        "osnovni_glasnik": "Službeni glasnik RS, br. 73/2019",
        "izmene": ["94/2024", "109/2025"],
        "datum_precisecenog_teksta": "2025-12-04",
    },
    "zakon_o_trzistu_kapitala": {
        "naziv": "Zakon o tržištu kapitala",
        "osnovni_glasnik": "Službeni glasnik RS, br. 129/2021",
        "izmene": ["109/2025"],
        "datum_precisecenog_teksta": "2025-12-04",
    },
    "zakon_o_sprecavanju_pranja_novca_i_finansiranja_terorizma": {
        "naziv": "Zakon o sprečavanju pranja novca i finansiranja terorizma",
        "osnovni_glasnik": "Službeni glasnik RS, br. 113/2017",
        "izmene": ["91/2019", "153/2020", "92/2023", "94/2024", "19/2025"],
        "datum_precisecenog_teksta": "2025-03-06",
    },
}
