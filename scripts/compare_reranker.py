"""Inspect baseline vs opt-in cross-encoder over *new*, independently labeled cases.

Single: --document ID --question '...'
Batch:  --cases evaluation/rerank_cases.jsonl
Never looks at the 12-question holdout and never calls Ollama.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tech_specs.web_runtime import AgentResources


def _ids(hits):
    return [hit["chunk"]["chunk_id"] for hit in hits]


def metrics(ids, gold, k=5):
    """Only report labeled measures; no gold -> metrics=None."""
    if not gold:
        return None
    relevant = set(gold)
    predicted = ids[:k]
    return {
        "recall_at_k": sum(x in relevant for x in predicted) / len(relevant),
        "reciprocal_rank": next((1 / (i + 1) for i, x in enumerate(predicted) if x in relevant), 0),
        "precision_at_k": sum(x in relevant for x in predicted) / k,
    }


def inspect(resources, case, *, method="hybrid", top_k=6):
    doc, q = case["document"], case["question"]
    if not doc.startswith("user-"):
        raise ValueError("This experiment is restricted to imported datasheets; do not tune original holdout")
    baseline = resources._retriever(method, doc)
    experimental = resources._retriever(method, doc, rerank=True)
    first = baseline.search(q, top_k=top_k, document=doc)
    second = experimental.search(q, top_k=top_k, document=doc)
    gold = case.get("relevant_chunk_ids") or []
    return {
        "question": q, "document": doc,
        "method": method,
        "baseline": [{"rank": i + 1, "id": h["chunk"]["chunk_id"], "page": h["chunk"].get("page"),
                      "preview": h["chunk"].get("content", "")[:240]} for i, h in enumerate(first)],
        "reranked": [{"rank": i + 1, "id": h["chunk"]["chunk_id"], "page": h["chunk"].get("page"),
                      "score": h.get("score"), "preview": h["chunk"].get("content", "")[:240]}
                     for i, h in enumerate(second)],
        "gold_ids": gold,
        "baseline_metrics": metrics(_ids(first), gold, top_k),
        "reranked_metrics": metrics(_ids(second), gold, top_k),
    }


def load_cases(path):
    cases = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        if not isinstance(case.get("document"), str) or not isinstance(case.get("question"), str):
            raise ValueError(f"Invalid case on line {i}")
        gold = case.get("relevant_chunk_ids", [])
        if not isinstance(gold, list) or any(not isinstance(x, str) for x in gold):
            raise ValueError(f"Invalid relevant_chunk_ids on line {i}")
        cases.append(case)
    if not cases:
        raise ValueError("No cases found")
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--document")
    ap.add_argument("--question")
    ap.add_argument("--cases", type=Path)
    ap.add_argument("--method", choices=("bm25", "vector", "hybrid"), default="hybrid")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--output", type=Path, help="New JSON path; refuses to overwrite")
    args = ap.parse_args()
    if args.top_k < 1 or args.top_k > 20:
        ap.error("--top-k must be between 1 and 20")
    if args.cases:
        if args.document or args.question:
            ap.error("Use --cases or --document/--question, not both")
        cases = load_cases(args.cases)
    elif args.document and args.question:
        cases = [{"question": args.question, "document": args.document}]
    else:
        ap.error("Provide --cases or --document and --question")
    if args.output and args.output.exists():
        ap.error("Output exists; choose a different path to preserve previous results")
    resources = AgentResources(ROOT)
    try:
        reports = []
        for case in cases:
            result = inspect(resources, case, method=args.method, top_k=args.top_k)
            reports.append(result)
            print("\nQuestion:", result["question"])
            for label in ("baseline", "reranked"):
                print(label.upper())
                for hit in result[label]:
                    print(f"  #{hit['rank']}  PDF page {hit['page']}  {hit['id']}")
                if result[label + "_metrics"]:
                    print("  Labeled metrics:", result[label + "_metrics"])
            print("Label only NEW evaluation questions before inspecting rankings for meaningful metrics.")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({"cases": reports}, indent=2, ensure_ascii=False), encoding="utf-8")
            print("Saved:", args.output)
    finally:
        resources.close()


if __name__ == "__main__":
    main()
