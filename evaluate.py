"""Academic evaluation and ablation study runner for the RAG Chatbot (20 Q&A benchmark)."""

import asyncio
import csv
import json
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.llm import LLMClient, LLMRequestError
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
    low = answer.lower()
    refused = any(marker in low for marker in REFUSAL_MARKERS)
    if is_ood:
        return 1.0 if refused else 0.0
    return 1.0 if (not refused or len(sources) > 0) else 0.0


async def _evaluate_all() -> dict[str, Any]:
    cfg = get_settings()
    qa_path = cfg.evaluation_dir / "qa_dataset.json"
    dataset = json.loads(qa_path.read_text(encoding="utf-8"))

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
    config_summaries: dict[str, dict[str, Any]] = {}

    for config_name, strategy, mode in ABLATION_CONFIGS:
        print(f"\n=== Running config: {config_name} ===")
        records_for_cfg: list[dict[str, Any]] = []

        for item in dataset:
            qid = item["id"]
            category = item["category"]
            question = item["question"]
            ground_truth = item["ground_truth"]
            expected = item["expected_sources"]
            is_ood = category == "out_of_domain"

            if strategy is None:
                sources = []
                context_text = ""
                try:
                    answer = await llm.generate_baseline_answer(question)
                except LLMRequestError as exc:
                    answer = f"[LLM Error: {exc}]"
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
                    answer = (
                        "Maaf, informasi yang relevan tidak ditemukan di dokumen yang tersedia saat ini."
                    )
                else:
                    try:
                        answer = await llm.generate_answer(question, chunks, [])
                    except LLMRequestError as exc:
                        answer = f"[LLM Error: {exc}]"

                recall_k = None if is_ood else compute_recall_at_k(retrieved_files, expected)
                ctx_prec = None if is_ood else compute_context_precision(retrieved_files, expected)

            ood_acc = compute_out_of_domain_accuracy(answer, sources, is_ood)
            if is_ood and strategy is not None and not sources:
                faithfulness = 1.0
                answer_relevance = 1.0
            else:
                try:
                    judged = await llm.judge_rag_response(question, context_text, answer, ground_truth)
                except LLMRequestError:
                    judged = {"faithfulness": 0.0, "answer_relevance": 0.0}
                faithfulness = judged["faithfulness"]
                answer_relevance = judged["answer_relevance"]
                await asyncio.sleep(0.25)

            has_inline_citation = ("[" in answer and ".pdf]" in answer.lower()) if not is_ood else None
            record = {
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
            records_for_cfg.append(record)
            all_records.append(record)
            print(
                f"  {qid} [{category:13s}] R@K={recall_k} CP={ctx_prec} "
                f"Faith={faithfulness:.2f} Rel={answer_relevance:.2f}"
            )
            await asyncio.sleep(0.25)

        in_domain = [r for r in records_for_cfg if r["category"] != "out_of_domain"]
        ood_rows = [r for r in records_for_cfg if r["category"] == "out_of_domain"]
        single_rows = [r for r in records_for_cfg if r["category"] == "single_hop"]
        multi_rows = [r for r in records_for_cfg if r["category"] == "multi_hop"]

        def _avg(rows: list[dict[str, Any]], key: str) -> float | None:
            vals = [r[key] for r in rows if r[key] is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        config_summaries[config_name] = {
            "total_questions": len(records_for_cfg),
            "recall_at_k": _avg(in_domain, "recall_at_k"),
            "recall_single_hop": _avg(single_rows, "recall_at_k"),
            "recall_multi_hop": _avg(multi_rows, "recall_at_k"),
            "context_precision": _avg(in_domain, "context_precision"),
            "faithfulness": _avg(records_for_cfg, "faithfulness") or 0.0,
            "answer_relevance": _avg(records_for_cfg, "answer_relevance") or 0.0,
            "ood_accuracy": _avg(ood_rows, "ood_accuracy") or 0.0,
            "citation_rate": round(
                sum(1 for r in in_domain if r["has_inline_citation"]) / len(in_domain), 4
            ),
        }

    cfg.evaluation_dir.mkdir(parents=True, exist_ok=True)
    (cfg.evaluation_dir / "results.json").write_text(
        json.dumps(all_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_fields = [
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
    with (cfg.evaluation_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(all_records)

    summary_payload = {
        "dataset_size": len(dataset),
        "embedding_model": cfg.embedding_model,
        "llm_provider": cfg.llm_provider,
        "llm_model": cfg.llm_model,
        "top_k": cfg.top_k,
        "similarity_threshold": cfg.similarity_threshold,
        "configs": config_summaries,
    }
    (cfg.evaluation_dir / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary_payload


if __name__ == "__main__":
    summary = asyncio.run(_evaluate_all())
    print("\n=== SUMMARY ===")
    print(json.dumps(summary["configs"], indent=2))
