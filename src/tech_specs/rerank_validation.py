"""Quote-grounded, read-only evaluation of optional cross-encoder reranking.

Labels are authored as source quotes BEFORE the run. We match those quotes
against the full local corpus, not against retrieval results. Other relevant
chunks may exist: metrics measure *annotated evidence recall*, not complete
relevance judgment or factual accuracy.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics
import unicodedata
from pathlib import Path
from typing import Any


def compact(text: str) -> str:
    """Normalize PDF hyphenation, whitespace and typography for short quote matching."""
    value = unicodedata.normalize("NFKC", str(text)).casefold()
    value = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", value)
    return re.sub(r"[^a-z0-9]+", "", value)


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    ids = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in ids:
            raise ValueError(f"Duplicate or missing case ID on line {number}")
        ids.add(case_id)
        for field in ("question", "document", "reference_answer"):
            if not isinstance(case.get(field), str) or not case[field].strip():
                raise ValueError(f"Missing {field} on line {number}")
        if not case["document"].startswith("user-"):
            raise ValueError("Only imported datasheets are allowed in this experiment")
        quotes = case.get("evidence_quotes")
        if not isinstance(quotes, list) or not quotes or any(
            not isinstance(s, str) or len(compact(s)) < 12 for s in quotes
        ):
            raise ValueError(f"Case {case_id} requires source quotes with >=12 normalized chars")
        # The original benchmark gold is never loaded, imported or consulted.
        if "relevant_chunk_ids" in case or "gold_ids" in case:
            raise ValueError(f"Case {case_id} must use predeclared source quotes, not ranking-derived IDs")
        cases.append(case)
    if not cases:
        raise ValueError("Empty evaluation set")
    return cases


def match_quote_ids(case: dict[str, Any], chunks: list[dict]) -> list[str]:
    """Return independent gold IDs; evidence_quotes are OR alternatives."""
    quotes = [compact(q) for q in case["evidence_quotes"]]
    matched = []
    for chunk in chunks:
        if chunk.get("document") != case["document"]:
            continue
        body = compact(chunk.get("content", ""))
        if any(q in body for q in quotes):
            matched.append(str(chunk["chunk_id"]))
    return sorted(set(matched))


def validate_labels(cases: list[dict], chunks_by_doc: dict[str, list[dict]]) -> dict[str, list[str]]:
    """Fail *before retrieval* when any source quote is absent from the corpus."""
    gold = {}
    missing = []
    for case in cases:
        ids = match_quote_ids(case, chunks_by_doc.get(case["document"], []))
        if not ids:
            missing.append(case["id"])
        gold[case["id"]] = ids
    if missing:
        raise ValueError("Source quotes not found in imported chunks: " + ", ".join(missing)
                         + ". Verify source PDF version and exact phrase in chunks.jsonl; "
                           "do not choose IDs by inspecting a reranked result.")
    return gold


def retrieval_metrics(ids: list[str], gold_ids: list[str], *, k: int = 5) -> dict[str, float]:
    if k <= 0 or not gold_ids:
        raise ValueError("Positive k and prevalidated gold labels required")
    relevant = set(gold_ids)
    prefix = ids[:k]
    ranks = [i for i, cid in enumerate(prefix, 1) if cid in relevant]
    dcg = sum(1.0 / math.log2(i + 1) for i in ranks)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return {
        "hit_at_k": float(bool(ranks)),
        "annotated_recall_at_k": len(ranks) / len(relevant),
        "precision_at_k_annotated": len(ranks) / k,
        "mrr_at_k": (1.0 / ranks[0]) if ranks else 0.0,
        "ndcg_at_k_annotated": dcg / ideal,
    }


def mean_metrics(reports: list[dict], arm: str) -> dict[str, float]:
    if not reports:
        raise ValueError("No reports")
    keys = reports[0][arm]["metrics"]
    out = {key: round(statistics.mean(x[arm]["metrics"][key] for x in reports), 4)
           for key in keys}
    out["median_ms"] = round(statistics.median(x[arm]["median_ms"] for x in reports), 1)
    return out


def summarize(reports: list[dict], *, expected_count: int) -> dict:
    baseline = mean_metrics(reports, "baseline")
    reranked = mean_metrics(reports, "reranked")
    return {
        "cases_run": len(reports),
        "full_suite": len(reports) == expected_count,
        "baseline": baseline,
        "reranked": reranked,
        "delta_rerank_minus_baseline": {
            k: round(reranked[k] - baseline[k], 4) for k in baseline if k != "median_ms"
        },
        "latency_note": "Per-query warm median in milliseconds, excludes first model download and cold start",
        "metric_scope": "Partial gold: matches independently predeclared source quotes; not exhaustive relevance or answer accuracy",
    }


def corpus_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_review_csv(path: Path, reports: list[dict]) -> None:
    fields = ["id", "document", "question", "arm", "reference_answer", "status", "answer_visible", "answer_elapsed_ms",
              "answer", "cited_chunk_ids", "citation_matches_annotated_gold", "manual_correct",
              "manual_complete", "manual_citation_support", "review_notes"]
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for report in reports:
            for arm in ("baseline", "reranked"):
                result = report[arm].get("answer_result") or {}
                cited = result.get("cited_chunk_ids") or []
                annotated = set(report["gold_chunk_ids"])
                writer.writerow({
                    "id": report["id"], "document": report["document"],
                    "question": report["question"], "arm": arm,
                    "reference_answer": report["reference_answer"],
                    "status": result.get("status", ""),
                    "answer_visible": result.get("answer_visible", ""),
                    "answer_elapsed_ms": result.get("elapsed_ms", ""),
                    "answer": result.get("answer", ""),
                    "cited_chunk_ids": "; ".join(cited),
                    "citation_matches_annotated_gold": (
                        sum(cid in annotated for cid in cited) / len(cited) if cited else ""
                    ),
                    "manual_correct": "", "manual_complete": "",
                    "manual_citation_support": "", "review_notes": "",
                })
