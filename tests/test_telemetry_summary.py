"""Offline reporting and percentile tests."""
import importlib.util
import json
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "scripts" / "summarize_telemetry.py"
spec = importlib.util.spec_from_file_location("summarize_telemetry", PATH)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_percentiles_and_stage_statistics():
    assert script.percentile([], .5) is None
    assert script.percentile([10, 20, 30], .5) == 20
    assert script.percentile([10, 20, 30], .95) == 29.0
    rows = [
        {"schema_version": 1, "total_ms": 20, "status": "review_required",
         "stages_ms": {"retrieval": 5, "generation": 10},
         "counts": {"model_operations": 2}, "repairs": 1},
        {"schema_version": 1, "total_ms": 40, "status": "local_checks_passed",
         "stages_ms": {"retrieval": 7, "generation": 20},
         "counts": {"model_operations": 4}, "repairs": 0},
    ]
    summary = script.summarize(rows)
    assert summary["requests"] == 2
    assert summary["latency_ms"]["median"] == 30
    assert summary["model_operations_median"] == 3
    assert summary["repairs_total"] == 1
    assert summary["stages_median_ms"]["generation"] == 15


def test_reporter_reads_jsonl(tmp_path):
    file = tmp_path / "traces.jsonl"
    file.write_text(json.dumps({"schema_version": 1, "total_ms": 10}) + "\n", encoding="utf-8")
    assert len(script.read_records(file)) == 1
