import json
from pathlib import Path

import pymupdf

from config import LAWS, RAW_DIR, PROCESSED_DIR

LATIN_EXT_B_START = 0x0180 # Start of Unicode block
LATIN_EXT_B_END = 0x024F # End of Unicode block
BLOCK_TYPE_TEXT = 0  # PyMuPDF: 0 = text, 1 = image

"""True if text contains at least one Latin Extended-B character"""
def is_corrupted(text: str) -> bool:
    return any(LATIN_EXT_B_START <= ord(ch) <= LATIN_EXT_B_END for ch in text)


def extract_pdf(pdf_path: Path) -> dict:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF nije pronađen: {pdf_path}")

    pages = []
    total_blocks = 0
    skipped_blocks = 0

    with pymupdf.open(pdf_path) as doc:
        for page_index, page in enumerate(doc, start=1):
            kept = []
            for block in page.get_text("blocks", sort=True):
                text, block_type = block[4], block[6]
                if block_type != BLOCK_TYPE_TEXT:
                    continue
                text = text.strip()
                if not text:
                    continue
                total_blocks += 1
                if is_corrupted(text):
                    skipped_blocks += 1
                    continue
                kept.append(text)
            pages.append({"strana": page_index, "tekst": "\n".join(kept)})

    return {
        "fajl": pdf_path.name,
        "broj_strana": len(pages),
        "tekstualni_blokovi": total_blocks,
        "preskoceni_blokovi": skipped_blocks,
        "strane": pages,
    }


def main() -> None:
    out_dir = PROCESSED_DIR / "extracted"
    out_dir.mkdir(parents=True, exist_ok=True)

    for key, meta in LAWS.items():
        result = extract_pdf(RAW_DIR / f"{key}.pdf")
        result.update(
            {
                "kljuc": key,
                "naziv": meta["naziv"],
                "datum_precisecenog_teksta": meta["datum_precisecenog_teksta"],
            }
        )
        out_file = out_dir / f"{key}.json"
        out_file.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
