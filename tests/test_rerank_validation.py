"""Offline tests. No actual LLM, Qdrant, document import or cross-encoder download."""
import json
import math
from pathlib import Path

import pytest

from tech_specs.rerank_validation import (compact, load_cases, match_quote_ids,
    validate_labels, retrieval_metrics, summarize, write_review_csv)


CASES = Path(__file__).resolve().parents[1] / "evaluation" / "rerank_validation_v1.jsonl"


def doc_chunk(cid, content, doc="user-mock", page=1):
    return {"chunk_id": cid, "document": doc, "page": page, "content": content}


def test_new_benchmark_manifest_is_independent_and_complete():
    cases = load_cases(CASES)
    assert len(cases) == 16
    assert len({c["id"] for c in cases}) == 16
    assert sum(c["id"].startswith("nv_esp_") for c in cases) == 8
    assert sum(c["id"].startswith("nv_rp_") for c in cases) == 8
    assert all(c["evidence_quotes"] and c["reference_answer"] for c in cases)
    assert all("relevant_chunk_ids" not in c for c in cases)


def test_compact_normalizes_pdf_line_wrapping_and_punctuation():
    assert compact("XTS-AES to protect developers’ programs") == compact(
        "XTS–AES   to protect developers'\nprograms")
    assert compact("264kB") == compact("264 kB")
    assert compact("Micro-pro\ncessor") == compact("Microprocessor")


def test_evidence_quote_match_document_scoped():
    case = {"document": "user-mock", "evidence_quotes": ["384 KB of ROM: for booting"]}
    chunks = [doc_chunk("yes", "384 KB of ROM: for booting and core functions"),
              doc_chunk("no", "384 KB of ROM: for booting", "other"),
              doc_chunk("irrelevant", "384 KB of unrelated memory")]
    assert match_quote_ids(case, chunks) == ["yes"]


def test_two_quote_alternatives_are_disjunction():
    case = {"document": "user-mock", "evidence_quotes": ["264 kB SRAM six banks", "264kB memory"]}
    assert match_quote_ids(case, [doc_chunk("a", "264kB memory")]) == ["a"]


def test_unmatched_anchor_refused_before_retrieval():
    case = {"id": "abc", "document": "user-mock", "evidence_quotes": ["123 unknown fact"]}
    with pytest.raises(ValueError, match="abc"):
        validate_labels([case], {"user-mock": [doc_chunk("x", "different data")]})


def test_metrics_perfect_first_hit_and_cutoff():
    s = retrieval_metrics(["gold", "noise"], ["gold"], k=5)
    assert s["hit_at_k"] == 1
    assert s["mrr_at_k"] == 1
    assert s["annotated_recall_at_k"] == 1
    assert s["precision_at_k_annotated"] == .2
    assert s["ndcg_at_k_annotated"] == 1
    assert retrieval_metrics(["irrelevant"] * 5 + ["gold"], ["gold"], k=5)["hit_at_k"] == 0


def test_mrr_ndcg_rank_three():
    s = retrieval_metrics(["x", "y", "good"], ["good"], k=5)
    assert s["mrr_at_k"] == pytest.approx(1/3)
    assert s["ndcg_at_k_annotated"] == pytest.approx(1 / math.log2(4))


def test_invalid_unlabeled_metrics_not_invented():
    with pytest.raises(ValueError):
        retrieval_metrics(["a"], [], k=5)


def test_duplicate_case_id_rejected(tmp_path):
    path = tmp_path / "cases.jsonl"
    one = {"id": "x", "question": "Question", "document": "user-abc", "reference_answer": "answer",
           "evidence_quotes": ["long enough source quote"]}
    path.write_text(json.dumps(one) + "\n" + json.dumps(one), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_cases(path)


def test_wrong_doc_scope_rejected(tmp_path):
    path = tmp_path / "cases.jsonl"
    c = {"id": "x", "question": "Question", "document": "attiny85", "reference_answer": "answer",
         "evidence_quotes": ["long enough source quote"]}
    path.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(ValueError, match="imported datasheets"):
        load_cases(path)


def test_summary_partial_marked():
    one = {"baseline": {"metrics": retrieval_metrics(["x"], ["x"]), "median_ms": 4.0},
           "reranked": {"metrics": retrieval_metrics(["x"], ["x"]), "median_ms": 12.0}}
    summary = summarize([one], expected_count=16)
    assert summary["cases_run"] == 1 and summary["full_suite"] is False
    assert summary["baseline"]["hit_at_k"] == 1
    assert summary["reranked"]["median_ms"] == 12.0


def test_csv_exports_review_fields_without_fabricating_judgments(tmp_path):
    one = {"id": "x", "document": "user-mock", "question": "question",
           "reference_answer": "answer", "gold_chunk_ids": ["a"],
           "baseline": {"answer_result": {"status": "coverage_review_recommended", "answer_visible": True,
                     "answer": "answer", "cited_chunk_ids": ["a", "wrong"]}},
           "reranked": {"answer_result": {"status": "review_required", "answer_visible": False,
                     "answer": "", "cited_chunk_ids": []}}}
    path = tmp_path / "review.csv"
    write_review_csv(path, [one])
    text = path.read_text(encoding="utf-8-sig")
    assert text.count("manual_correct") == 1
    assert "0.5" in text
    assert "review_required" in text
    with pytest.raises(FileExistsError):
        write_review_csv(path, [one])


def test_retrieval_comparison_uses_exact_same_gold_and_reports_latency():
    """Exercise the actual runner with fake search results; no models involved."""
    import importlib.util
    import sys
    script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_rerank_validation.py"
    spec = importlib.util.spec_from_file_location("local_eval_runner", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class FakeRetriever:
        def __init__(self, ids):
            self.ids = ids
        def search(self, q, top_k=5, document=None):
            return [{"chunk": {"chunk_id": cid, "page": index + 1}}
                    for index, cid in enumerate(self.ids[:top_k])]

    class FakeResources:
        def _retriever(self, method, doc, rerank=False):
            assert method == "hybrid" and doc == "user-test"
            return FakeRetriever(["gold", "a", "b"] if rerank else ["a", "b", "gold"])

    case = {"id": "new", "document": "user-test", "question": "What?",
            "reference_answer": "answer"}
    result = module.benchmark_case(FakeResources(), case, ["gold"], k=3, repeats=2)
    assert result["baseline"]["metrics"]["mrr_at_k"] == pytest.approx(1/3)
    assert result["reranked"]["metrics"]["mrr_at_k"] == 1
    assert len(result["baseline"]["repeated_ms"]) == 2
    assert result["baseline"]["median_ms"] >= 0
