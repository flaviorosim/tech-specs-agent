"""Compare Hybrid vs Hybrid+cross-encoder using source-grounded NEW questions.

No benchmark v3 dev/test files, old rankings or old answer keys are read.
No model training or reindexing. Run on the user's own imported datasheets.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tech_specs.rerank_validation import (corpus_sha256, load_cases, retrieval_metrics,
                                         summarize, validate_labels, write_review_csv)


def _load_corpus(root: Path, doc: str) -> tuple[list[dict], Path]:
    from tech_specs.retrieval import load_chunks
    from tech_specs.custom_docs import get_custom_document, library_dir
    get_custom_document(root, doc)
    corpus = library_dir(root) / doc / "chunks.jsonl"
    if not corpus.is_file():
        raise FileNotFoundError(corpus)
    return load_chunks(corpus), corpus


def _extract_answer(state: dict) -> dict:
    from tech_specs.web_runtime import status_details
    status = str(state.get("status") or "unknown")
    _, _, visible = status_details(status)
    work = state.get("working_result") or state.get("original_result") or {}
    presentation = state.get("citation_presentation") or {}
    cited = presentation.get("cited_chunk_ids") or (work.get("citation_check") or {}).get("cited_chunk_ids") or []
    # This is an answer for *manual review*, not an automatically graded correct answer.
    answer = (presentation.get("answer") or work.get("draft") or "") if visible else ""
    return {"status": status, "answer_visible": visible,
            "answer": answer, "cited_chunk_ids": cited,
            "repairs": state.get("repairs", 0)}


def _timed_search(retriever, question: str, doc: str, top_k: int, *, pool_k: int | None = None) -> tuple[list[dict], float]:
    start = time.perf_counter()
    # For the baseline, fetch the SAME 20-candidate pool available to the
    # reranker, then take its first k. This isolates reordering vs pool size.
    hits = retriever.search(question, top_k=pool_k or top_k, document=doc)
    return hits[:top_k], (time.perf_counter() - start) * 1000


def benchmark_case(resources, case: dict, gold: list[str], *, k: int = 5,
                   repeats: int = 2, answers: bool = False,
                   model: str = "qwen3:4b") -> dict:
    doc, q = case["document"], case["question"]
    base = resources._retriever("hybrid", doc)
    rerank = resources._retriever("hybrid", doc, rerank=True)
    objects = {"baseline": base, "reranked": rerank}
    pool_k = max(k, getattr(rerank, "pool_k", 20))
    timings = {"baseline": [], "reranked": []}
    last = {}
    for rep in range(repeats):
        # Alternating order reduces warm-cache/order bias; single process avoids Qdrant locks.
        for arm in (("baseline", "reranked") if rep % 2 == 0 else ("reranked", "baseline")):
            hits, elapsed = _timed_search(objects[arm], q, doc, k,
                                          pool_k=pool_k if arm == "baseline" else None)
            timings[arm].append(elapsed)
            last[arm] = hits
    report = {"id": case["id"], "document": doc, "question": q,
              "shared_candidate_pool_k": pool_k,
              "reference_answer": case["reference_answer"],
              "gold_chunk_ids": gold, "source_page": case.get("source_page")}
    for arm in ("baseline", "reranked"):
        ids = [str(hit["chunk"]["chunk_id"]) for hit in last[arm]]
        report[arm] = {
            "chunk_ids": ids,
            "pages": [hit["chunk"].get("page") for hit in last[arm]],
            "metrics": retrieval_metrics(ids, gold, k=k),
            "median_ms": round(statistics.median(timings[arm]), 1),
            "repeated_ms": [round(v, 1) for v in timings[arm]],
        }
    if answers:
        for arm in ("baseline", "reranked"):
            start = time.perf_counter()
            state = resources.ask(q, method="hybrid", document=doc, rerank=(arm == "reranked"),
                                  model=model, top_k=k)
            answer = _extract_answer(state)
            answer["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
            report[arm]["answer_result"] = answer
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Quote-labeled retrieval evaluation (new documents only)")
    parser.add_argument("--cases", type=Path,
                        default=Path("evaluation/rerank_validation_v1.jsonl"))
    parser.add_argument("--labels-only", action="store_true", help="Verify source quotes without loading any model")
    parser.add_argument("--output", type=Path, help="New JSON output (will not overwrite)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--answers", action="store_true", help="Also run Qwen3 via Ollama for manual review")
    parser.add_argument("--model", default="qwen3:4b")
    args = parser.parse_args(argv)
    if args.top_k < 1 or args.top_k > 20 or args.repeats not in (1, 2, 3, 4, 5):
        parser.error("--top-k must be 1..20 and --repeats 1..5")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.labels_only and args.output is None:
        parser.error("Specify --output for reproducibility (or use --labels-only)")
    output = args.output
    review_path = output.with_name(output.stem + "_review.csv") if output else None
    if output and (output.exists() or (args.answers and review_path.exists())):
        parser.error("Output or review file already exists. Use a new filename; never overwrite previous runs.")

    case_path = args.cases.resolve()
    all_cases = load_cases(case_path)
    cases = all_cases[:args.limit] if args.limit else all_cases
    corpus_by_doc = {}
    corpus_hashes = {}
    for doc in sorted({x["document"] for x in cases}):
        corpus, path = _load_corpus(ROOT, doc)
        corpus_by_doc[doc] = corpus
        corpus_hashes[doc] = corpus_sha256(path)
    # All labels are checked BEFORE resources/retrievers/reranker are initialized.
    gold = validate_labels(cases, corpus_by_doc)
    for case in cases:
        print(f"LABEL {case['id']}: {len(gold[case['id']])} matching chunks")
    if args.labels_only:
        print(f"All {len(cases)} source-grounded cases validated. No retrieval or model was run.")
        return 0

    from tech_specs.web_runtime import AgentResources
    resources = AgentResources(ROOT)
    reports = []
    try:
        # Explicit warmup: model download and first initialization are excluded from timings.
        warmup = resources._retriever("hybrid", cases[0]["document"], rerank=True)
        warmup.scorer.score("warmup sentence", ["warmup passage about microcontrollers"])
        resources._retriever("hybrid", cases[0]["document"]).search(
            cases[0]["question"], top_k=1, document=cases[0]["document"])
        for i, case in enumerate(cases, 1):
            report = benchmark_case(resources, case, gold[case["id"]], k=args.top_k,
                                    repeats=args.repeats, answers=args.answers, model=args.model)
            reports.append(report)
            old, new = report["baseline"]["metrics"], report["reranked"]["metrics"]
            print(f"[{i}/{len(cases)}] {case['id']} "
                  f"hit@{args.top_k} {old['hit_at_k']:.0f}->{new['hit_at_k']:.0f} "
                  f"MRR {old['mrr_at_k']:.2f}->{new['mrr_at_k']:.2f} "
                  f"median ms {report['baseline']['median_ms']}->{report['reranked']['median_ms']}")
            if args.answers:
                print("  Answer statuses:", report["baseline"]["answer_result"]["status"],
                      "->", report["reranked"]["answer_result"]["status"])
    finally:
        resources.close()

    summary = summarize(reports, expected_count=len(all_cases))
    import platform
    from tech_specs.reranking import DEFAULT_RERANK_MODEL
    tracked = ["src/tech_specs/reranking.py", "src/tech_specs/evidence_search.py",
               "src/tech_specs/web_runtime.py", "src/tech_specs/rerank_validation.py"]
    source_hashes = {s: corpus_sha256(ROOT / s) for s in tracked if (ROOT / s).is_file()}
    payload = {
        "python_version": platform.python_version(),
        "rerank_model": DEFAULT_RERANK_MODEL,
        "source_sha256": source_hashes,
        "evaluation_name": "rerank_validation_v1_new_questions",
        "cases_file_sha256": corpus_sha256(case_path),
        "corpus_sha256": corpus_hashes,
        "top_k": args.top_k, "repeats": args.repeats, "answers_run": args.answers,
        "method": "hybrid", "reranker_enabled_for": "reranked",
        "summary": summary, "cases": reports,
    }
    print("\nSUMMARY:\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    print("Saved:", output)
    if args.answers:
        write_review_csv(review_path, reports)
        print("Manual answer review:", review_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
