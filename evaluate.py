"""Academic evaluation and ablation study runner for the RAG Chatbot (20 Q&A benchmark)."""

import argparse
import asyncio
import csv
import json
from typing import Any

from app.config import get_settings
from app.llm import LLMClient
from app.rag import RAGStore, SentenceTransformerEmbedder

REFUSAL_MARKERS = (
    "tidak ditemukan",
    "tidak tersedia",
    "di luar konteks",
    "di luar dokumen",
    "tidak ada informasi",
    "tidak terdapat",
    "maaf",
)

ABLATION_CONFIGS = (
    ("baseline_no_rag", None, None),
    ("rag_fixed_dense", "fixed", "dense"),
    ("rag_recursive_dense", "recursive", "dense"),
    ("rag_recursive_hybrid", "recursive", "hybrid"),
)

CSV_FIELDS = [
    "config",
    "id",
    "category",
    "question",
    "expected_sources",
    "retrieved_sources",
    "recall_at_k",
    "context_precision",
    "faithfulness",
    "answer_relevance",
    "ood_accuracy",
    "has_inline_citation",
    "answer",
]


def is_error_answer(answer: str) -> bool:
    """Return True if an evaluation answer captured an upstream LLM failure."""
    return answer.strip().startswith("[LLM Error:")


def compute_recall_at_k(retrieved_files: list[str], expected_files: list[str]) -> float:
    """Fraction of expected source documents retrieved in the top-K results."""
    if not expected_files:
        return 1.0
    retrieved_set = set(retrieved_files)
    hits = sum(1 for f in expected_files if f in retrieved_set)
    return round(hits / len(expected_files), 4)


def compute_context_precision(retrieved_files: list[str], expected_files: list[str]) -> float:
    """Fraction of retrieved chunks originating from expected source documents."""
    if not retrieved_files:
        return 0.0
    expected_set = set(expected_files)
    relevant = sum(1 for f in retrieved_files if f in expected_set)
    return round(relevant / len(retrieved_files), 4)


def compute_out_of_domain_accuracy(answer: str, sources: list[Any], is_ood: bool) -> float:
    """Score 1.0 when out-of-domain queries are accurately refused without hallucination."""
    if is_error_answer(answer):
        return 0.0
    low = answer.lower()
    refused = any(marker in low for marker in REFUSAL_MARKERS)
    if is_ood:
        return 1.0 if refused else 0.0
    return 1.0 if (not refused or len(sources) > 0) else 0.0


async def _evaluate_single_item(
    config_name: str,
    strategy: str | None,
    mode: str | None,
    item: dict[str, Any],
    stores: dict[str, RAGStore],
    llm: LLMClient,
    pace_seconds: float,
) -> dict[str, Any]:
    qid = item["id"]
    category = item["category"]
    question = item["question"]
    ground_truth = item["ground_truth"]
    expected = item["expected_sources"]
    is_ood = category == "out_of_domain"

    if strategy is None:
        sources: list[dict[str, Any]] = []
        context_text = ""
        answer = await llm.generate_baseline_answer(question)
        await asyncio.sleep(pace_seconds)
        recall_k = None
        ctx_prec = None
    else:
        chunks = stores[strategy].search("eval", question, mode=mode or "dense")
        sources = [
            {
                "filename": c.filename,
                "chunk_index": c.chunk_index,
                "score": c.score,
                "dense_score": c.dense_score,
                "bm25_score": c.bm25_score,
            }
            for c in chunks
        ]
        retrieved_files = [c.filename for c in chunks]
        context_text = "\n\n".join(f"[{c.filename}] {c.text}" for c in chunks)

        if not chunks:
            answer = "Maaf, informasi yang relevan tidak ditemukan di dokumen yang tersedia saat ini."
        else:
            answer = await llm.generate_answer(question, chunks, [])
            await asyncio.sleep(pace_seconds)

        recall_k = None if is_ood else compute_recall_at_k(retrieved_files, expected)
        ctx_prec = None if is_ood else compute_context_precision(retrieved_files, expected)

    ood_acc = compute_out_of_domain_accuracy(answer, sources, is_ood)
    if is_ood and strategy is not None and not sources:
        faithfulness = 1.0
        answer_relevance = 1.0
    else:
        judged = await llm.judge_rag_response(question, context_text, answer, ground_truth)
        await asyncio.sleep(pace_seconds)
        faithfulness = judged["faithfulness"]
        answer_relevance = judged["answer_relevance"]

    has_inline_citation = ("[" in answer and ".pdf]" in answer.lower()) if not is_ood else None
    return {
        "config": config_name,
        "id": qid,
        "category": category,
        "question": question,
        "expected_sources": "; ".join(expected),
        "retrieved_sources": "; ".join(dict.fromkeys(s["filename"] for s in sources)),
        "recall_at_k": recall_k,
        "context_precision": ctx_prec,
        "faithfulness": faithfulness,
        "answer_relevance": answer_relevance,
        "ood_accuracy": ood_acc if is_ood else None,
        "has_inline_citation": has_inline_citation,
        "answer": answer,
    }


def _summarize_records(all_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for config_name, _, _ in ABLATION_CONFIGS:
        rows = [r for r in all_records if r["config"] == config_name]
        if not rows:
            continue
        in_domain = [r for r in rows if r["category"] != "out_of_domain"]
        ood_rows = [r for r in rows if r["category"] == "out_of_domain"]
        single_rows = [r for r in rows if r["category"] == "single_hop"]
        multi_rows = [r for r in rows if r["category"] == "multi_hop"]

        def _avg(subset: list[dict[str, Any]], key: str) -> float | None:
            vals = [r[key] for r in subset if r[key] is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        summaries[config_name] = {
            "total_questions": len(rows),
            "error_count": sum(1 for r in rows if is_error_answer(r["answer"])),
            "recall_at_k": _avg(in_domain, "recall_at_k"),
            "recall_single_hop": _avg(single_rows, "recall_at_k"),
            "recall_multi_hop": _avg(multi_rows, "recall_at_k"),
            "context_precision": _avg(in_domain, "context_precision"),
            "faithfulness": _avg(rows, "faithfulness") or 0.0,
            "answer_relevance": _avg(rows, "answer_relevance") or 0.0,
            "ood_accuracy": _avg(ood_rows, "ood_accuracy") or 0.0,
            "citation_rate": round(
                sum(1 for r in in_domain if r["has_inline_citation"]) / len(in_domain), 4
            ),
        }
    return summaries


async def _evaluate_all(repair_only: bool = False, pace_seconds: float = 2.5) -> dict[str, Any]:
    cfg = get_settings()
    qa_path = cfg.evaluation_dir / "qa_dataset.json"
    dataset = json.loads(qa_path.read_text(encoding="utf-8"))

    existing_map: dict[tuple[str, str], dict[str, Any]] = {}
    results_json_path = cfg.evaluation_dir / "results.json"
    if repair_only and results_json_path.exists():
        for row in json.loads(results_json_path.read_text(encoding="utf-8")):
            existing_map[(row["config"], row["id"])] = row

    embedder = SentenceTransformerEmbedder(cfg.embedding_model)
    stores: dict[str, RAGStore] = {}
    for strategy in ("fixed", "recursive"):
        store = RAGStore(
            embedder=embedder,
            similarity_threshold=cfg.similarity_threshold,
            top_k=cfg.top_k,
            chunking_strategy=strategy,
            index_dir=cfg.index_dir,
        )
        store.load_or_build_default_docs(cfg.default_docs_dir)
        stores[strategy] = store

    llm = LLMClient(provider=cfg.llm_provider, api_key=cfg.llm_api_key, model=cfg.llm_model)
    all_records: list[dict[str, Any]] = []

    for config_name, strategy, mode in ABLATION_CONFIGS:
        print(f"\n=== Running config: {config_name} ===", flush=True)
        for item in dataset:
            prev = existing_map.get((config_name, item["id"]))
            needs_refresh = (
                prev is None
                or is_error_answer(prev["answer"])
                or (item["category"] == "out_of_domain" and strategy is not None and bool(prev["retrieved_sources"]))
            )
            if repair_only and not needs_refresh and prev is not None:
                all_records.append(prev)
                continue

            record = await _evaluate_single_item(
                config_name, strategy, mode, item, stores, llm, pace_seconds
            )
            all_records.append(record)
            print(
                f"  {record['id']} [{record['category']:13s}] R@K={record['recall_at_k']} "
                f"CP={record['context_precision']} Faith={record['faithfulness']:.2f} "
                f"Rel={record['answer_relevance']:.2f}",
                flush=True,
            )

    cfg.evaluation_dir.mkdir(parents=True, exist_ok=True)
    results_json_path.write_text(
        json.dumps(all_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (cfg.evaluation_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_records)

    summary_payload = {
        "dataset_size": len(dataset),
        "embedding_model": cfg.embedding_model,
        "llm_provider": cfg.llm_provider,
        "llm_model": cfg.llm_model,
        "top_k": cfg.top_k,
        "similarity_threshold": cfg.similarity_threshold,
        "configs": _summarize_records(all_records),
    }
    (cfg.evaluation_dir / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 20-Q&A RAG ablation evaluation.")
    parser.add_argument(
        "--repair",
        action="store_true",
        help="Only re-evaluate errored rows or OOD rows affected by threshold calibration.",
    )
    parser.add_argument("--pace", type=float, default=2.5, help="Seconds between LLM API calls.")
    args = parser.parse_args()
    summary = asyncio.run(_evaluate_all(repair_only=args.repair, pace_seconds=args.pace))
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary["configs"], indent=2), flush=True)
