import json
import sys
import time
from pathlib import Path

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
from src.config import EVALUATION_DIR, PROCESSED_DIR, REPORTS_DIR  # noqa: E402

CHROMA_DIR = PROCESSED_DIR / "chroma"
GROUND_TRUTH = EVALUATION_DIR / "ground_truth.json"
REPORT_DIR = REPORTS_DIR / "retrieval_eval"

MODEL_NAME = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "
TOP_K = 5
LATENCY_RUNS = 5

COLLECTIONS = {
    "A (kb_fixed)": "kb_fixed",
    "B (kb_articles)": "kb_articles",
}


def precision_at_5(retrieved, relevant):
    hits = sum(1 for item in retrieved if item in relevant)
    return hits / TOP_K


def recall_at_5(retrieved, relevant):
    if not relevant:
        raise ValueError("Ground truth nema relevantne članove.")
    found = {item for item in retrieved if item in relevant}
    return len(found) / len(relevant)


def reciprocal_rank(retrieved, relevant):
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1 / rank
    return 0.0


def gt_pairs(item):
    return {(r["law"], str(r["article"])) for r in item["relevant"]}


def retrieve_pairs(col, model, question):
    emb = model.encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=[emb], n_results=TOP_K, include=["metadatas"])
    pairs = []
    for meta in res["metadatas"][0]:
        clan = meta.get("clan", -1)
        clan_str = "" if clan == -1 else str(clan)
        pairs.append((meta.get("zakon", ""), clan_str))
    return pairs


def measure_search_latency(col, model, question, runs=LATENCY_RUNS):
    retrieve_pairs(col, model, question)  # warm-up run excluded from timing
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        retrieve_pairs(col, model, question)
        times.append((time.perf_counter() - start) * 1000)
    return round(sum(times) / len(times), 2)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    ground_truth = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collections = {name: client.get_collection(col_name) for name, col_name in COLLECTIONS.items()}
    model = SentenceTransformer(MODEL_NAME)

    rows = []
    for qid, item in ground_truth.items():
        relevant = gt_pairs(item)
        for name, col in collections.items():
            retrieved = retrieve_pairs(col, model, item["question"])
            rows.append({
                "pitanje": qid,
                "pristup": name,
                "precision_at_5": round(precision_at_5(retrieved, relevant), 4),
                "recall_at_5": round(recall_at_5(retrieved, relevant), 4),
                "mrr": round(reciprocal_rank(retrieved, relevant), 4),
                "search_latency_ms": measure_search_latency(col, model, item["question"]),
            })

    df = pd.DataFrame(rows)
    df.to_csv(REPORT_DIR / "retrieval_results.csv", index=False, encoding="utf-8-sig")
    (REPORT_DIR / "retrieval_results.md").write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
