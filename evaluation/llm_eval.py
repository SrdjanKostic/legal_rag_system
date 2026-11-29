import json
import os
import sys
import time
from pathlib import Path

import chromadb
import pandas as pd
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import EVALUATION_DIR, PROCESSED_DIR, REPORTS_DIR

CHROMA_DIR = PROCESSED_DIR / "chroma"
GROUND_TRUTH = EVALUATION_DIR / "ground_truth.json"
REPORT_DIR = REPORTS_DIR / "llm_eval"

MODEL_NAME = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "
TOP_K = 5

COLLECTIONS = {
    "A (kb_fixed)": "kb_fixed",
    "B (kb_articles)": "kb_articles",
}

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"
MAX_RETRIES = 6
PAUSE_BETWEEN_CALLS_S = 15  # delay between requests to avoid 429 rate-limit errors

SYSTEM_PROMPT = (
    "Ti si pravni asistent. Odgovaraj isključivo na osnovu dostavljenih izvora. "
    "Za svaku tvrdnju navedi zakon i član u zagradi, npr. (Zakon o tržištu kapitala, član 271). "
    "Ako odgovor nije u dostavljenim izvorima, napiši: Odgovor nije u dostavljenim izvorima. "
    "Odgovaraj na srpskom jeziku, latinicom."
)

load_dotenv(PROJECT_ROOT / ".env")

"""Ground truth formatted as text: 'Zakon..., član 20; Zakon..., član 24'"""
def gt_label(item):
    return "; ".join(f"{r['law']}, član {r['article']}" for r in item["relevant"])

"""Returns top 5 chunks as a list of (law, article, text). Article -1 means no article."""
def retrieve_docs(col, model, question):
    emb = model.encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=[emb], n_results=TOP_K, include=["documents", "metadatas"])
    return [
        (meta.get("zakon", ""), meta.get("clan", -1), text)
        for meta, text in zip(res["metadatas"][0], res["documents"][0])
    ]


def build_context(fragments):
    parts = []
    for zakon, clan, text in fragments:
        header = f"[{zakon}, član {clan}]" if clan != -1 else f"[{zakon}]"
        parts.append(f"{header}\n{text}")
    return "\n\n".join(parts)


def citations(fragments):
    seen = []
    for zakon, clan, _ in fragments:
        label = f"{zakon}, član {clan}" if clan != -1 else zakon
        if label not in seen:
            seen.append(label)
    return "; ".join(seen)


def ask_llm(question, context):
    api_key = os.environ.get("GROQ_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": GROQ_MODEL,
        "temperature": 0,
        "max_completion_tokens": 2048,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Izvori:\n{context}\n\nPitanje: {question}"},
        ],
    }

    for attempt in range(1, MAX_RETRIES + 1):
        start = time.perf_counter()
        resp = requests.post(GROQ_URL, headers=headers, json=payload, timeout=120)
        latency_ms = (time.perf_counter() - start) * 1000

        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt == MAX_RETRIES:
                resp.raise_for_status()
            wait = float(resp.headers.get("retry-after", 30 * attempt))
            time.sleep(wait)
            continue

        resp.raise_for_status()
        answer = resp.json()["choices"][0]["message"]["content"]
        return answer, round(latency_ms, 2)

    raise RuntimeError("Groq API nije odgovorio posle svih pokušaja.")


def write_markdown_report(path, records):
    lines = ["# Odgovori LLM-a", ""]
    current_q = None
    for rec in records:
        if rec["pitanje"] != current_q:
            current_q = rec["pitanje"]
            lines += [f"## {current_q}", "", f"**Pitanje:** {rec['pitanje_tekst']}", "",
                      f"**Ground truth:** {rec['ground_truth']}", ""]
        lines += [
            f"### Pristup {rec['pristup']}",
            "",
            f"**Izvori u kontekstu:** {rec['izvori_u_kontekstu']}",
            "",
            f"**Latencija LLM-a (ms):** {rec['latencija_llm_ms']}",
            "",
            "**Odgovor:**",
            "",
            rec["odgovor"],
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    if not os.environ.get("GROQ_API_KEY"):
        raise SystemExit("Nedostaje GROQ_API_KEY u .env fajlu u root folderu projekta.")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    ground_truth = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collections = {name: client.get_collection(col_name) for name, col_name in COLLECTIONS.items()}
    model = SentenceTransformer(MODEL_NAME)

    records = []
    first_call = True
    for qid, item in ground_truth.items():
        for name, col in collections.items():
            if not first_call:
                time.sleep(PAUSE_BETWEEN_CALLS_S)
            first_call = False

            fragments = retrieve_docs(col, model, item["question"])
            answer, latency_ms = ask_llm(item["question"], build_context(fragments))
            records.append({
                "pitanje": qid,
                "pitanje_tekst": item["question"],
                "pristup": name,
                "ground_truth": gt_label(item),
                "izvori_u_kontekstu": citations(fragments),
                "odgovor": answer,
                "latencija_llm_ms": latency_ms,
            })

    latency_df = pd.DataFrame(records)[["pitanje", "pristup", "latencija_llm_ms"]]
    latency_df.to_csv(REPORT_DIR / "llm_latency.csv", index=False, encoding="utf-8-sig")

    write_markdown_report(REPORT_DIR / "llm_answers.md", records)

    print(latency_df.to_string(index=False))


if __name__ == "__main__":
    main()
