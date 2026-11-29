import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import EVALUATION_DIR, PROCESSED_DIR, REPORTS_DIR  # noqa: E402

CHROMA_DIR = PROCESSED_DIR / "chroma"
GROUND_TRUTH = EVALUATION_DIR / "ground_truth.json"
REPORT_DIR = REPORTS_DIR / "hybrid_eval"

MODEL_NAME = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "
TOP_K = 5
LATENCY_RUNS = 5

COLLECTIONS = {
    "A (kb_fixed)": "kb_fixed",
    "B (kb_articles)": "kb_articles",
}

# Hybrid search parameters
CANDIDATES = 50   # number of candidates taken from each list before fusion
RRF_K = 60        # constant in the RRF formula: 1 / (RRF_K + rank)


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


# --- Hybrid search ---

def tokenize(text):
    return re.findall(r"[a-zčćšđž0-9]+", text.lower())


class HybridIndex:
    def __init__(self, col):
        data = col.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.meta_by_id = dict(zip(data["ids"], data["metadatas"]))
        self.bm25 = BM25Okapi([tokenize(doc) for doc in data["documents"]])


def hybrid_pairs(index, col, model, question):
    emb = model.encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()
    vec_res = col.query(query_embeddings=[emb], n_results=CANDIDATES)
    vector_ids = vec_res["ids"][0]

    scores = index.bm25.get_scores(tokenize(question))
    order = np.argsort(-scores)[:CANDIDATES]
    bm25_ids = [index.ids[i] for i in order if scores[i] > 0]

    fused = defaultdict(float)
    for ranked_ids in (vector_ids, bm25_ids):
        for rank, doc_id in enumerate(ranked_ids, start=1):
            fused[doc_id] += 1 / (RRF_K + rank)

    top_ids = sorted(fused, key=fused.get, reverse=True)[:TOP_K]

    pairs = []
    for doc_id in top_ids:
        meta = index.meta_by_id[doc_id]
        clan = meta.get("clan", -1)
        clan_str = "" if clan == -1 else str(clan)
        pairs.append((meta.get("zakon", ""), clan_str))
    return pairs


def measure_hybrid_latency(index, col, model, question, runs=LATENCY_RUNS):
    hybrid_pairs(index, col, model, question)  # warm-up run, excluded from timing
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        hybrid_pairs(index, col, model, question)
        times.append((time.perf_counter() - start) * 1000)
    return round(sum(times) / len(times), 2)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    ground_truth = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    model = SentenceTransformer(MODEL_NAME)

    indexes = {}
    for name, col_name in COLLECTIONS.items():
        col = client.get_collection(col_name)
        start = time.perf_counter()
        index = HybridIndex(col)
        build_ms = (time.perf_counter() - start) * 1000
        print(f"BM25 indeks za {name}: gradnja {build_ms:.0f} ms")
        indexes[name] = (col, index)

    rows = []
    for qid, item in ground_truth.items():
        relevant = gt_pairs(item)
        for name, (col, index) in indexes.items():
            retrieved = hybrid_pairs(index, col, model, item["question"])
            rows.append({
                "pitanje": qid,
                "pristup": f"H {name}",
                "precision_at_5": round(precision_at_5(retrieved, relevant), 4),
                "recall_at_5": round(recall_at_5(retrieved, relevant), 4),
                "mrr": round(reciprocal_rank(retrieved, relevant), 4),
                "search_latency_ms": measure_hybrid_latency(index, col, model, item["question"]),
            })

    df = pd.DataFrame(rows)
    df.to_csv(REPORT_DIR / "hybrid_results.csv", index=False, encoding="utf-8-sig")
    (REPORT_DIR / "hybrid_results.md").write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
