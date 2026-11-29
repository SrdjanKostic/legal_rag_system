import json
import re

import tiktoken

from config import LAWS, PROCESSED_DIR

CLEANED_DIR = PROCESSED_DIR / "cleaned"
CHUNKS_DIR = PROCESSED_DIR / "chunks"

MAX_TOKENS = 420
OVERLAP_TOKENS = 60
SPLIT_MARGIN = 5    # token margin when splitting an oversized line

ENC = tiktoken.get_encoding("cl100k_base")

# Article header in cleaned text (Latin script): e.g. "Član 8.", "Član 44a*"
ARTICLE_LINE = re.compile(r"^Član\s+(\d+)\s*([a-zđčćšž]?)\.?\s*\**\s*$")
# Paragraph (stav) start: e.g. "(2) ..."
STAV_LINE = re.compile(r"^\((\d+)\)")


def ntok(text: str) -> int:
    return len(ENC.encode(text))


def split_long_text(text: str, max_tokens: int):
    toks = ENC.encode(text)
    return [ENC.decode(toks[i:i + max_tokens]) for i in range(0, len(toks), max_tokens)]


def load_lines(data: dict):
    out = []
    for page in data["strane"]:
        for raw in page["tekst"].split("\n"):
            line = raw.strip()
            if line:
                out.append((page["strana"], line))
    return out


def is_title_candidate(line: str) -> bool:
    return len(line) <= 90 and not re.search(r"[.;:,)]$", line) and not STAV_LINE.match(line)


# --- Approach A: fixed-size chunks ---

def chunk_fixed(lines, info: dict):
    units = []
    clan = None
    for page, line in lines:
        m = ARTICLE_LINE.match(line)
        if m:
            clan = int(m.group(1))
        if ntok(line) <= MAX_TOKENS:
            pieces = [line]
        else:
            pieces = split_long_text(line, MAX_TOKENS - SPLIT_MARGIN)
        for piece in pieces:
            units.append((page, piece, clan))

    groups = []
    i = 0
    while i < len(units):
        buf, j = [], i
        while j < len(units):
            candidate = buf + [units[j]]
            if buf and ntok("\n".join(p for _, p, _ in candidate)) > MAX_TOKENS:
                break
            buf = candidate
            j += 1
        groups.append(buf)
        start, back = j, 0
        while start - 1 > i and back + ntok(units[start - 1][1]) <= OVERLAP_TOKENS:
            start -= 1
            back += ntok(units[start][1])
        i = start

    records = []
    for n, buf in enumerate(groups, start=1):
        text = "\n".join(piece for _, piece, _ in buf)
        records.append({
            "id": f"{info['kljuc']}::A::{n:05d}",
            "pristup": "A",
            "kljuc": info["kljuc"],
            "zakon": info["naziv"],
            "datum_precisecenog_teksta": info["datum"],
            "clan": buf[0][2],
            "strana_od": buf[0][0],
            "strana_do": buf[-1][0],
            "tokena": ntok(text),
            "tekst": text,
        })
    return records


# --- Approach B: article-based chunks ---

def article_segments(lines):
    segs = []
    cur = None
    preamble = 0
    for page, line in lines:
        m = ARTICLE_LINE.match(line)
        if m:
            naslov = None
            if cur and cur["redovi"] and is_title_candidate(cur["redovi"][-1][1]):
                naslov = cur["redovi"].pop()
            cur = {
                "clan": int(m.group(1)),
                "sufiks": m.group(2),
                "naslov": naslov,   # (page, line) or None
                "redovi": [],   # (page, line)
            }
            segs.append(cur)
        elif cur is None:
            preamble += 1
        else:
            cur["redovi"].append((page, line))
    return segs, preamble


def pack_lines(pairs, head: str):
    def fits(rows) -> bool:
        return ntok(head + "\n" + "\n".join(r for _, r in rows)) <= MAX_TOKENS

    packs, cur = [], []
    for page, line in pairs:
        if ntok(head + "\n" + line) <= MAX_TOKENS:
            pieces = [line]
        else:
            pieces = split_long_text(line, MAX_TOKENS - ntok(head) - SPLIT_MARGIN)
        for piece in pieces:
            candidate = cur + [(page, piece)]
            if cur and not fits(candidate):
                packs.append(cur)
                cur = [(page, piece)]
            else:
                cur = candidate
    if cur:
        packs.append(cur)
    return packs


def split_article(pairs, head: str):
    groups, cur = [], []
    for page, line in pairs:
        if STAV_LINE.match(line) and cur:
            groups.append(cur)
            cur = []
        cur.append((page, line))
    if cur:
        groups.append(cur)

    parts = []
    for group in groups:
        m = STAV_LINE.match(group[0][1])
        stav = m.group(1) if m else None
        packs = pack_lines(group, head)
        for k, pack in enumerate(packs, start=1):
            parts.append((stav, k if len(packs) > 1 else None, pack))
    return parts


def chunk_articles(segs, info: dict):
    records = []
    for seg_idx, seg in enumerate(segs, start=1):
        pairs = ([seg["naslov"]] if seg["naslov"] else []) + seg["redovi"]
        if not pairs:
            continue
        head = f"{info['naziv']}, član {seg['clan']}{seg['sufiks']}."
        whole = head + "\n" + "\n".join(line for _, line in pairs)
        if ntok(whole) <= MAX_TOKENS:
            parts = [(None, None, pairs)]
        else:
            parts = split_article(pairs, head)
        for n, (stav, deo, part) in enumerate(parts, start=1):
            text = head + "\n" + "\n".join(line for _, line in part)
            records.append({
                "id": f"{info['kljuc']}::B::{seg_idx:05d}::{n}",
                "pristup": "B",
                "kljuc": info["kljuc"],
                "zakon": info["naziv"],
                "datum_precisecenog_teksta": info["datum"],
                "clan": seg["clan"],
                "sufiks": seg["sufiks"],
                "stav": stav,
                "deo": deo,
                "strana_od": part[0][0],
                "strana_do": part[-1][0],
                "tokena": ntok(text),
                "tekst": text,
            })
    return records


def main() -> None:
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    all_a, all_b = [], []

    for key, meta in LAWS.items():
        in_file = CLEANED_DIR / f"{key}.json"
        if not in_file.exists():
            raise FileNotFoundError(
                f"Nedostaje {in_file}. Prvo pokrenite: python src/text_cleaner.py"
            )

        data = json.loads(in_file.read_text(encoding="utf-8"))
        info = {
            "kljuc": key,
            "naziv": meta["naziv"],
            "datum": meta["datum_precisecenog_teksta"],
        }
        lines = load_lines(data)

        all_a += chunk_fixed(lines, info)
        segs, _ = article_segments(lines)
        all_b += chunk_articles(segs, info)

    (CHUNKS_DIR / "kb_fixed.json").write_text(
        json.dumps(all_a, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (CHUNKS_DIR / "kb_articles.json").write_text(
        json.dumps(all_b, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Pristup A (kb_fixed): {len(all_a)} fragmenata")
    print(f"Pristup B (kb_articles): {len(all_b)} fragmenata")


if __name__ == "__main__":
    main()
