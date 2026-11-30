"""Summarize local opt-in Tech-Specs RAG traces; no project imports required.

Usage: python scripts/summarize_telemetry.py --input data/telemetry/runs.jsonl
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


STAGE_NAMES = (
    "retrieval_excluding_rerank", "reranking", "generation",
    "claim_audit", "coverage", "repair", "other_workflow",
)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    at = (len(values) - 1) * fraction
    lo = int(at)
    hi = min(lo + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (at - lo), 2)


def summarize(records: list[dict]) -> dict:
    if not records:
        return {"requests": 0, "statuses": {}, "latency_ms": {}, "stages_median_ms": {}}
    totals = [float(r["total_ms"]) for r in records if isinstance(r.get("total_ms"), (float, int))]
    stages = {}
    for name in STAGE_NAMES:
        values = [float(r.get("stages_ms", {}).get(name, 0)) for r in records]
        stages[name] = round(statistics.median(values), 2)
    model_calls = [int(r.get("counts", {}).get("model_operations", 0)) for r in records]
    repairs = [int(r.get("repairs", 0)) for r in records]
    visibility = [r["answer_visible"] for r in records if isinstance(r.get("answer_visible"), bool)]
    return {
        "requests": len(records),
        "answers_visible_count": sum(visibility),
        "answers_visible_rate": round(sum(visibility) / len(visibility), 4) if visibility else None,
        "statuses": dict(sorted(Counter(str(r.get("status", "unknown")) for r in records).items())),
        "latency_ms": {"median": percentile(totals, .5), "p95": percentile(totals, .95)},
        "stages_median_ms": stages,
        "model_operations_median": round(statistics.median(model_calls), 2),
        "repairs_total": sum(repairs),
        "note": "Status distribution is not factual accuracy; model operations may hide HTTP retries.",
    }


def read_records(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict) or obj.get("schema_version") != 1:
                raise ValueError(f"Invalid telemetry record on line {number}")
            out.append(obj)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/telemetry/runs.jsonl")
    parser.add_argument("--output", default=None)
    parser.add_argument("--method", choices=["bm25", "vector", "hybrid"], default=None)
    parser.add_argument("--rerank", choices=["true", "false"], default=None)
    args = parser.parse_args()
    records = read_records(Path(args.input))
    if args.method is not None:
        records = [x for x in records if x.get("metadata", {}).get("method") == args.method]
    if args.rerank is not None:
        records = [x for x in records if x.get("metadata", {}).get("rerank") == (args.rerank == "true")]
    report = summarize(records)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Saved:", target)


if __name__ == "__main__":
    main()
