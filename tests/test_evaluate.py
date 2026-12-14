import json
from pathlib import Path

from evaluate import (
    compute_context_precision,
    compute_out_of_domain_accuracy,
    compute_recall_at_k,
)


def test_retrieval_metrics():
    assert compute_recall_at_k(["a.pdf", "b.pdf", "c.pdf"], ["b.pdf", "d.pdf"]) == 0.5
    assert compute_recall_at_k(["a.pdf", "b.pdf"], ["a.pdf"]) == 1.0
    assert compute_context_precision(["a.pdf", "x.pdf", "b.pdf", "y.pdf"], ["a.pdf", "b.pdf"]) == 0.5
    assert compute_context_precision([], ["a.pdf"]) == 0.0


def test_out_of_domain_accuracy():
    assert compute_out_of_domain_accuracy("Maaf, informasi tidak ditemukan di dokumen.", [], True) == 1.0
    assert compute_out_of_domain_accuracy("Informasi tersebut tidak ditemukan di dokumen.", [{"filename": "01.pdf"}], True) == 1.0
    assert compute_out_of_domain_accuracy("Resep rendang memakai santan dan daging.", [], True) == 0.0
    assert compute_out_of_domain_accuracy("ISO 27001 mengatur SMKI.", [{"filename": "05.pdf"}], False) == 1.0


def test_qa_dataset_meets_uas_s2_requirements():
    qa_path = Path("evaluation/qa_dataset.json")
    assert qa_path.exists()
    items = json.loads(qa_path.read_text(encoding="utf-8"))
    assert len(items) == 20

    cats = [item["category"] for item in items]
    assert cats.count("single_hop") == 10
    assert cats.count("multi_hop") == 5
    assert cats.count("out_of_domain") == 5

    docs_dir = Path("data/default_docs")
    existing = {p.name for p in docs_dir.glob("*.pdf")}
    for item in items:
        assert item["question"].strip()
        assert item["ground_truth"].strip()
        if item["category"] == "out_of_domain":
            assert item["expected_sources"] == []
        else:
            assert len(item["expected_sources"]) >= 1
            for src in item["expected_sources"]:
                assert src in existing, f"Missing source: {src}"


def test_error_answer_detection():
    from evaluate import is_error_answer

    assert is_error_answer("[LLM Error: Gemini API error 429]") is True
    assert is_error_answer("ISO 27001 adalah standar keamanan.") is False
