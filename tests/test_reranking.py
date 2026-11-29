"""Offline reranking tests — no Qdrant, Ollama or model download."""
import pytest
from tech_specs.reranking import RerankingRetriever


def hit(cid, text, doc="user-a"):
    return {"chunk": {"chunk_id": cid, "content": text, "document": doc, "page": 2}, "score": 0.1}


class Retriever:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, query, top_k=5, document=None):
        self.calls.append((query, top_k, document))
        return self.hits[:top_k]


class Scorer:
    model_name = "fake-cross-encoder"

    def score(self, q, texts):
        return [10.0 if "architecture" in x else -1.0 for x in texts]


def test_new_reranker_moves_explicit_support_to_top():
    base = Retriever([hit("memory", "CPU memory flash"), hit("arch", "CPU architecture")])
    obj = RerankingRetriever(base, Scorer(), pool_k=8)
    hits = obj.search("What CPU architecture?", top_k=2, document="user-a")
    assert [h["chunk"]["chunk_id"] for h in hits] == ["arch", "memory"]
    assert hits[0]["first_stage_rank"] == 2
    assert base.calls[0] == ("What CPU architecture?", 8, "user-a")
    assert hits[0]["chunk"]["content"] == "CPU architecture"


def test_no_cross_document_leakage():
    base = Retriever([hit("foreign", "CPU architecture", "other"), hit("local", "CPU memory")])
    res = RerankingRetriever(base, Scorer()).search("CPU?", document="user-a")
    assert [r["chunk"]["chunk_id"] for r in res] == ["local"]


def test_duplicate_and_ties_preserve_baseline_order():
    base = Retriever([hit("x", "a"), hit("x", "a"), hit("z", "b")])
    class Equal:
        def score(self, q, texts):
            return [0 for _ in texts]
    out = RerankingRetriever(base, Equal()).search("hello")
    assert [r["chunk"]["chunk_id"] for r in out] == ["x", "z"]


def test_invalid_scores_do_not_silently_fall_back():
    class Bad:
        def score(self, q, texts):
            return [float("nan") for _ in texts]
    with pytest.raises(RuntimeError):
        RerankingRetriever(Retriever([hit("x", "a")]), Bad()).search("hi")


def test_empty_pool_and_settings():
    assert RerankingRetriever(Retriever([]), Scorer()).search("hi") == []
    with pytest.raises(ValueError):
        RerankingRetriever(Retriever([]), Scorer(), pool_k=0)


# ---- test_rerank_wiring integration tests ----
"""No-index wiring tests; ensure default is exactly the existing retrieval path."""
from tech_specs.web_runtime import AgentResources
from tech_specs.reranking import RerankingRetriever


class FakeBase:
    def search(self, query, top_k=5, document=None):
        return [{"chunk": {"chunk_id": "x", "document": "attiny85", "content": "watchdog", "page": 1}}]


class FakeScorer:
    def score(self, query, passages):
        return [0.5 for _ in passages]


def test_default_off_builtin_route_unchanged(tmp_path, monkeypatch):
    resources = AgentResources(tmp_path)
    baseline = FakeBase()
    monkeypatch.setattr(resources, "_base_retriever", lambda method, doc: baseline)
    assert resources._retriever("bm25", None) is baseline
    resources._cross_encoder = FakeScorer()
    enhanced = resources._retriever("bm25", None, rerank=True)
    assert isinstance(enhanced, RerankingRetriever)
    assert enhanced is resources._retriever("bm25", None, rerank=True)
    assert enhanced.search("hello", document="attiny85")[0]["score"] == 0.5
    assert resources._retriever("bm25", None) is baseline
    resources.close()
    assert resources._rerank_retrievers == {}


def test_source_evidence_uses_presentation_citations():
    from tech_specs.web_runtime import source_evidence
    hits = [
        {"chunk": {"chunk_id": x, "page": 4, "document": "doc", "content": x}}
        for x in ("old", "good")
    ]
    state = {"working_result": {"retrieval": {"hits": hits},
                                  "citation_check": {"cited_chunk_ids": ["old", "good"]}},
             "citation_presentation": {"cited_chunk_ids": ["good"]}}
    result = source_evidence(state)
    assert [x["chunk_id"] for x in result if x["cited"]] == ["good"]


# ---- test_compare_reranker integration tests ----
"""Offline evaluation: explicit labels, no gold means no fake accuracy."""
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_reranker.py"
spec = importlib.util.spec_from_file_location("compare_reranker", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_label_scoring_and_unlabeled_skip():
    assert module.metrics(["a", "b"], [], 2) is None
    result = module.metrics(["a", "b", "c"], ["b", "z"], 2)
    assert result == {"recall_at_k": 0.5, "reciprocal_rank": 0.5, "precision_at_k": 0.5}


def test_validated_cases(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"document":"user-x","question":"What does it support?","relevant_chunk_ids":[]}\n')
    assert module.load_cases(path)[0]["document"] == "user-x"


# ---- test_mcp_rerank integration tests ----
"""Read-only MCP service exposes opt-in reranking to outside callers."""
import json
from tech_specs.mcp_service import TechSpecsMCPService


class FakeResources:
    def __init__(self):
        self.last = None
    def _retriever(self, method, doc_id=None, *, rerank=False):
        self.last = (method, doc_id, rerank)
        return self
    def search(self, query, top_k=5, document=None):
        return [{"rank": 1, "chunk": {"chunk_id": "c1", "document": "attiny85",
                   "page": 1, "content": "Some text about ADC", "section": "Main", "content_type": "text"}}]
    def ask(self, q, **kwargs):
        self.last = kwargs
        return {"status": "coverage_review_recommended",
                "working_result": {"draft": "Answer [[c1]]", "citation_check": {"cited_chunk_ids": ["c1"]},
                                   "retrieval": {"hits": self.search(q)}},
                "citation_presentation": {"answer": "Answer [[c1]]", "cited_chunk_ids": ["c1"]}}


def test_mcp_passes_explicit_opt_in(tmp_path):
    p = tmp_path / "data" / "processed"
    p.mkdir(parents=True)
    (p / "chunks.jsonl").write_text(json.dumps({"chunk_id":"c1","document":"attiny85", "content":"hello"}))
    fake = FakeResources()
    svc = TechSpecsMCPService(tmp_path, resources=fake)
    result = svc.search_datasheet("ADC?", "attiny85", rerank=True)
    assert fake.last == ("bm25", None, True)
    assert result["rerank"] is True
    answer = svc.ask_datasheet("ADC?", "attiny85", rerank=True)
    assert fake.last["rerank"] is True
    assert answer["answer_visible"] is True
    assert answer["cited_chunk_ids"] == ["c1"]
