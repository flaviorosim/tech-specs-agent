"""Offline instrumentation tests: never fetch models, start Ollama, or open Qdrant."""
import json
import sys
import types
from pathlib import Path

import pytest
from tech_specs.observability import (
    RunTrace, ObservedRetriever, ObservedScorer, ObservedGenerator,
    ObservedJudge, ObservedCoverage, ObservedRepair,
    current_trace, observed_stage, summarize,
)
from tech_specs.web_runtime import AgentResources


class FastSampler:
    def start(self):
        return self

    def stop(self):
        return {"python_cpu_core_percent": 5.0, "resource_sampler": "fake"}


class FakeRetriever:
    def search(self, query, top_k=5, document=None):
        return [{"chunk": {"chunk_id": "id", "document": document or "attiny85", "content": "evidence"}}]


class FakeScorer:
    model_name = "fake-model"

    def score(self, query, passages):
        return [0.9] * len(passages)


class FakeGenerator:
    last_strategy = "local_llm"

    def generate(self, question, hits):
        return "A factual claim [[id]]"


class FakeTableGenerator:
    last_strategy = "not_run"

    def generate(self, question, hits):
        self.last_strategy = "source_table_extraction"
        return "table answer"


class FakeJudge:
    def judge(self, question, claim, by_id):
        return {"verdict": "supported"}


class FakeCoverage:
    def check(self, question, answer, hits=None):
        assert hits == [{"chunk": {"chunk_id": "id"}}]
        return {"verdict": "complete"}


class FakeRepair:
    def repair(self, question, hits, previous, feedback):
        return "fixed"


def test_wrapper_accounting_and_data_minimization(tmp_path):
    file = tmp_path / "telemetry" / "runs.jsonl"
    with RunTrace(file, document="esp32", method="hybrid", model="qwen3:4b",
                  rerank=True, resource_sampler_factory=FastSampler) as telemetry:
        assert current_trace() is telemetry
        retrieved = ObservedRetriever(FakeRetriever()).search("confidential question", document="esp32")
        assert ObservedScorer(FakeScorer()).score("confidential question", ["private source"]) == [0.9]
        assert ObservedGenerator(FakeGenerator()).generate("confidential question", retrieved)
        assert ObservedJudge(FakeJudge()).judge("q", "claim", {})
        assert ObservedCoverage(FakeCoverage()).check("q", "answer", hits=[{"chunk": {"chunk_id": "id"}}])
        assert ObservedRepair(FakeRepair()).repair("q", retrieved, "previous", "feedback")
        record = telemetry.finish(status="coverage_review_recommended", repairs=1)
    assert current_trace() is None
    assert record["counts"]["model_operations"] == 4
    assert record["counts"]["retrieval_operations"] == 1
    assert record["counts"]["reranking_operations"] == 1
    assert record["stages_ms"]["retrieval"] >= 0
    assert record["resources"]["resource_sampler"] == "fake"
    serialized = file.read_text(encoding="utf-8")
    assert "confidential question" not in serialized
    assert "private source" not in serialized
    assert "previous" not in serialized
    assert "source_table_checked" not in serialized
    assert json.loads(serialized)["status"] == "coverage_review_recommended"
    assert summarize(record)["total_ms"] >= 0
    assert len(serialized.splitlines()) == 1  # exactly one record per query


def test_table_short_circuit_is_not_counted_as_llm_call(tmp_path):
    with RunTrace(tmp_path / "traces.jsonl", document="attiny85", method="bm25",
                  model="qwen3:4b", rerank=False, resource_sampler_factory=FastSampler) as trace:
        assert ObservedGenerator(FakeTableGenerator()).generate("q", []) == "table answer"
        trace.finish(status="source_table_checked")
    assert trace.record["counts"].get("model_operations", 0) == 0
    assert trace.record["counts"]["generation_operations"] == 1


def test_exceptions_are_recorded_without_original_message(tmp_path):
    file = tmp_path / "traces.jsonl"
    with pytest.raises(ValueError, match="secret"):
        with RunTrace(file, document=None, method="bm25", model="qwen3:4b",
                      rerank=False, resource_sampler_factory=FastSampler):
            with observed_stage("retrieval"):
                raise ValueError("secret contents should not go to logs")
    record = json.loads(file.read_text(encoding="utf-8"))
    assert record["status"] == "error"
    assert record["exception_type"] == "ValueError"
    assert "secret" not in file.read_text(encoding="utf-8")
    assert current_trace() is None


def test_noop_outside_trace():
    assert ObservedRetriever(FakeRetriever()).search("hi")[0]["chunk"]["chunk_id"] == "id"
    assert ObservedScorer(FakeScorer()).score("hi", ["hello"]) == [0.9]
    assert current_trace() is None


def test_web_runtime_opt_in_and_off(tmp_path, monkeypatch):
    # Inject the existing citation presentation module only (not the real LLM).
    fake_mod = types.ModuleType("tech_specs.citation_precision")
    fake_mod.citation_presentation = lambda result: {"applied": False, "answer": None}
    monkeypatch.setitem(sys.modules, "tech_specs.citation_precision", fake_mod)

    class FakeGraph:
        def invoke(self, payload):
            with observed_stage("retrieval"):
                pass
            with observed_stage("coverage", model_operation=True):
                pass
            return {"status": "coverage_review_recommended", "working_result": {}, "repairs": 0}

    class Generator:
        last_strategy = "local_llm"
        last_extraction = None

    resources = AgentResources(tmp_path)
    key = (None, "bm25", "qwen3:4b", 6, 10, 4096, 1200, 1, True, False)
    resources._graphs[key] = (FakeGraph(), Generator())
    result = resources.ask("Question 123", observe=True)
    assert result["observability"]["status"] == "coverage_review_recommended"
    file = tmp_path / "data" / "telemetry" / "runs.jsonl"
    assert file.exists()
    assert "Question 123" not in file.read_text(encoding="utf-8")
    before = len(file.read_text(encoding="utf-8").splitlines())
    result = resources.ask("Question 123", observe=False)
    assert "observability" not in result
    after = len(file.read_text(encoding="utf-8").splitlines())
    assert before == after


def test_mcp_environment_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("TECH_SPECS_OBSERVABILITY", "1")
    fake_mod = types.ModuleType("tech_specs.citation_precision")
    fake_mod.citation_presentation = lambda result: {}
    monkeypatch.setitem(sys.modules, "tech_specs.citation_precision", fake_mod)
    class Graph:
        def invoke(self, payload):
            return {"status": "review_required", "working_result": {}, "repairs": 0}
    class Generator:
        last_strategy = "not_run"
        last_extraction = None
    service = AgentResources(tmp_path)
    key = (None, "bm25", "qwen3:4b", 6, 10, 4096, 1200, 1, True, False)
    service._graphs[key] = (Graph(), Generator())
    result = service.ask("Any question")
    assert result["observability"]["status"] == "review_required"
