import json

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import PROCESSED_DIR

CHUNKS_DIR = PROCESSED_DIR / "chunks"
CHROMA_DIR = PROCESSED_DIR / "chroma"

MODEL_NAME = "intfloat/multilingual-e5-small"
EMBED_DIM = 384
DOC_PREFIX = "passage: "
BATCH_SIZE = 64

COLLECTIONS = {
    "kb_fixed": "kb_fixed.json",        # approach A
    "kb_articles": "kb_articles.json",  # approach B
}


def to_metadata(rec: dict) -> dict:
    return {
        "pristup": rec["pristup"],
        "kljuc": rec["kljuc"],
        "zakon": rec["zakon"],
        "datum": rec["datum_precisecenog_teksta"],
        "clan": rec["clan"] if rec.get("clan") is not None else -1,
        "sufiks": rec.get("sufiks") or "",
        "stav": rec.get("stav") or "",
        "deo": rec.get("deo") or 0,
        "strana_od": rec["strana_od"] if rec.get("strana_od") is not None else -1,
        "strana_do": rec["strana_do"] if rec.get("strana_do") is not None else -1,
        "tokena": rec["tokena"],
    }


def main() -> None:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(MODEL_NAME)
    dim = model.get_embedding_dimension()
    if dim != EMBED_DIM:
        raise ValueError(f"Model ima {dim} dimenzija, očekivano {EMBED_DIM}.")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    for name, fname in COLLECTIONS.items():
        in_file = CHUNKS_DIR / fname
        if not in_file.exists():
            raise FileNotFoundError(
                f"Nedostaje {in_file}. Prvo pokrenite: python src/chunker.py"
            )

        records = json.loads(in_file.read_text(encoding="utf-8"))
        ids = [r["id"] for r in records]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Dupli ID-jevi u {fname}.")

        # Repeatable run: delete existing collection first
        try:
            client.delete_collection(name)
        except Exception:
            pass
        col = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})

        for start in tqdm(range(0, len(records), BATCH_SIZE), desc=name):
            batch = records[start:start + BATCH_SIZE]
            texts = [DOC_PREFIX + r["tekst"] for r in batch]
            emb = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
            col.add(
                ids=[r["id"] for r in batch],
                embeddings=emb.tolist(),
                documents=[r["tekst"] for r in batch],
                metadatas=[to_metadata(r) for r in batch],
            )

        print(f"{name}: {col.count()} fragmenata")


if __name__ == "__main__":
    main()
