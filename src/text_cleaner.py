import json
import re

from config import LAWS, PROCESSED_DIR

EXTRACTED_DIR = PROCESSED_DIR / "extracted"
CLEANED_DIR = PROCESSED_DIR / "cleaned"

# Appendix heading as it appears in the PIS PDF (Cyrillic)
APPENDIX_MARKER = "ОДРЕДБЕ КОЈЕ НИСУ УНЕТЕ У"

# Browser print headers/footers and page numbers
NOISE_PATTERNS = [
    re.compile(r"about:blank"),
    re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*(AM|PM)"),
    re.compile(r"^\d{1,4}$"),
    re.compile(r"^\d{1,4}/\d{1,4}$"),
]

# Article header in main text: e.g. "Члан 8.", "Члан 44а*" (without a period and with an asterisk)
ARTICLE_HEADER = re.compile(r"^Члан (\d+)\s*([а-я]?)\.?\s*\**\s*$")

# Ground truth candidate articles
REQUIRED_ARTICLES = {
    "zakon_o_alternativnim_investicionim_fondovima": [20, 24, 26, 27, 33],
    "zakon_o_trzistu_kapitala": [271, 272, 274, 278],
    "zakon_o_sprecavanju_pranja_novca_i_finansiranja_terorizma": [7, 8, 9, 42, 43],
}

# Repealed articles, confirmed in text („Брисани су називи чл. 63-67.“)
REPEALED_ARTICLES = {
    "zakon_o_sprecavanju_pranja_novca_i_finansiranja_terorizma": [63, 64, 65, 66, 67],
}

# 1:1 Serbian Cyrillic-to-Latin mapping (Љ→Lj, Њ→Nj, Џ→Dž are digraphs)
CYR_TO_LAT = {
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Ђ": "Đ", "Е": "E",
    "Ж": "Ž", "З": "Z", "И": "I", "Ј": "J", "К": "K", "Л": "L", "Љ": "Lj",
    "М": "M", "Н": "N", "Њ": "Nj", "О": "O", "П": "P", "Р": "R", "С": "S",
    "Т": "T", "Ћ": "Ć", "У": "U", "Ф": "F", "Х": "H", "Ц": "C", "Ч": "Č",
    "Џ": "Dž", "Ш": "Š",
}
TRANSLIT_TABLE = {}
for _cyr, _lat in CYR_TO_LAT.items():
    TRANSLIT_TABLE[ord(_cyr)] = _lat
    TRANSLIT_TABLE[ord(_cyr.lower())] = _lat.lower()

# Latin characters that look identical to Cyrillic characters (homoglyphs)
LATIN_LOOKALIKES = str.maketrans({
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М",
    "O": "О", "P": "Р", "T": "Т", "X": "Х",
})

# Special PDF characters to normalize
NORMALIZE_TABLE = str.maketrans(
    {"\u00a0": " ", "\u00ad": "", "\u2212": "-", "\u2012": "-", "\u02ee": '"'}
)

"""True if the line is a printed header, footer, or page number"""
def is_noise(line: str) -> bool:
    return any(p.search(line) for p in NOISE_PATTERNS)


def transliterate(text: str) -> str:
    return text.translate(TRANSLIT_TABLE)


def normalize(text: str) -> str:
    text = text.translate(NORMALIZE_TABLE)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def article_headers(lines_cyr):
    found = []
    for line in lines_cyr:
        probe = line.translate(LATIN_LOOKALIKES)
        m = ARTICLE_HEADER.match(probe)
        if m:
            found.append((int(m.group(1)), transliterate(m.group(2))))
    return found

"""Cleans a single law and returns the result dictionary for JSON output"""
def clean_law(key: str, meta: dict, data: dict) -> dict:
    all_lines = []
    for page in data["strane"]:
        for raw in page["tekst"].split("\n"):
            all_lines.append((page["strana"], raw.strip()))

    content = [(s, line) for s, line in all_lines if line and not is_noise(line)]

    cut_info = None
    for idx, (page_no, line) in enumerate(content):
        if APPENDIX_MARKER in line:
            cut_info = {"strana": page_no, "odsečeno_redova": len(content) - idx}
            content = content[:idx]
            break

    headers = article_headers([line for _, line in content])
    numbers = sorted({n for n, _ in headers})
    present = set(numbers)
    max_n = numbers[-1] if numbers else 0

    repealed = REPEALED_ARTICLES.get(key, [])
    missing = [n for n in range(1, max_n + 1) if n not in present]
    missing_unexpected = [n for n in missing if n not in repealed]

    required = REQUIRED_ARTICLES.get(key, [])
    required_check = {str(n): ("OK" if n in present else "NEDOSTAJE") for n in required}

    # Transliterate and normalize, grouped by page
    pages_out = {}
    for page_no, line in content:
        pages_out.setdefault(page_no, []).append(normalize(transliterate(line)))
    strane = [
        {"strana": p, "tekst": "\n".join(lines)}
        for p, lines in sorted(pages_out.items())
    ]

    return {
        "kljuc": key,
        "naziv": meta["naziv"],
        "datum_precisecenog_teksta": meta["datum_precisecenog_teksta"],
        "izmene": meta["izmene"],
        "odsecen_dodatak": cut_info,
        "broj_zaglavlja_clanova": len(headers),
        "najveci_broj_clana": max_n,
        "nedostajuci_brojevi": missing,
        "obrisani_clanovi": repealed,
        "nedostajuci_neocekivano": missing_unexpected,
        "provera_trazenih_clanova": required_check,
        "strane": strane,
    }


def main() -> None:
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)

    for key, meta in LAWS.items():
        in_file = EXTRACTED_DIR / f"{key}.json"
        if not in_file.exists():
            raise FileNotFoundError(
                f"Nedostaje {in_file}. Prvo pokrenite: python src/pdf_extractor.py"
            )

        data = json.loads(in_file.read_text(encoding="utf-8"))
        result = clean_law(key, meta, data)

        out_file = CLEANED_DIR / f"{key}.json"
        out_file.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
