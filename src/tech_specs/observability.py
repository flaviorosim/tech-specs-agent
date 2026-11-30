"""Opt-in, local, content-free observability for Tech-Specs Agent.

Provides one JSONL record per RAG request, with nested stage durations, a
best-effort resource sampler, and optional OpenTelemetry API spans. Does not
capture user questions, prompt text, answers, source content, or file paths.

This is *not* a quality evaluator. Its success metric is workflow visibility,
not independent factual accuracy. Model operations count logical calls to
adapter methods, not necessarily individual HTTP requests (the generator may
retry malformed JSON internally).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import os
import sys
from pathlib import Path
import threading
import time
import uuid
from typing import Any, Iterator

_ACTIVE: ContextVar["RunTrace | None"] = ContextVar("tech_specs_run_trace", default=None)


_OTEL_CONSOLE_CONFIGURED = False
_OTEL_CONFIG_LOCK = threading.Lock()


def configure_optional_otel_console():
    """Explicit opt-in: emit OTel spans to stderr, never MCP stdout."""
    global _OTEL_CONSOLE_CONFIGURED
    if os.environ.get("TECH_SPECS_OTEL_STDERR", "").lower() not in {"1", "true", "yes"}:
        return
    with _OTEL_CONFIG_LOCK:
        if _OTEL_CONSOLE_CONFIGURED:
            return
        try:
            from opentelemetry import trace
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor, ConsoleSpanExporter
        except ImportError:
            return
        # Attach an explicit stderr exporter even if the host supplied the SDK.
        # Never write JSON-RPC-disrupting span logs to MCP stdout.
        provider = trace.get_tracer_provider()
        if not isinstance(provider, TracerProvider):
            provider = TracerProvider()
            trace.set_tracer_provider(provider)
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter(out=sys.stderr)))
        _OTEL_CONSOLE_CONFIGURED = True


def _span(name: str, attrs: dict[str, Any]):
    """Return an OpenTelemetry span context, or a harmless no-op.

    OpenTelemetry requires an SDK exporter to persist spans. JSONL works
    independently of OpenTelemetry installation/configuration.
    """
    try:
        from opentelemetry import trace
    except ImportError:
        return nullcontext()
    tracer = trace.get_tracer("tech_specs.rag", "1.0.0")
    span = tracer.start_as_current_span("tech_specs." + name)
    # Contextmanager has an actual Span only after __enter__, so attributes
    # are attached by _OTelSpan below.
    return _OTelSpan(span, attrs)


class _OTelSpan:
    def __init__(self, span, attrs):
        self._span, self._attrs = span, attrs

    def __enter__(self):
        instance = self._span.__enter__()
        for name, value in self._attrs.items():
            if isinstance(value, (str, int, float, bool)):
                instance.set_attribute("tech_specs." + name, value)
        return instance

    def __exit__(self, kind, value, tb):
        return self._span.__exit__(kind, value, tb)


class ResourceSampler:
    """Low-frequency, best-effort RSS sampler. Never blocks an RAG request."""

    def __init__(self, interval_s: float = 0.5):
        self.interval_s = max(0.2, interval_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._psutil: Any = None
        self._rss_start: int | None = None
        self._rss_last: int | None = None
        self._rss_peak: int | None = None
        self._ollama_rss_peak: int | None = None
        self._ollama_cpu_start: dict[int, float] = {}
        self._ollama_cpu_end: dict[int, float] = {}
        self._cpu_start = time.process_time()
        self._begin = time.perf_counter()

    @staticmethod
    def _mb(value: int | None) -> float | None:
        return round(value / 1048576, 2) if value is not None else None

    def _sample(self):
        psutil = self._psutil
        if psutil is None:
            return
        try:
            rss = psutil.Process(os.getpid()).memory_info().rss
            if self._rss_start is None:
                self._rss_start = rss
            self._rss_last = rss
            self._rss_peak = max(self._rss_peak or 0, rss)
        except Exception:  # Metrics must never stop a technical answer.
            pass
        ollama_rss = 0
        ollama_found = False
        end_cpu: dict[int, float] = {}
        try:
            for proc in psutil.process_iter(attrs=["name", "memory_info", "cpu_times"]):
                try:
                    info = proc.info
                    name = (info.get("name") or "").lower()
                    if name not in {"ollama", "ollama.exe", "ollama_llama_server", "ollama_llama_server.exe"}:
                        continue
                    memory = info.get("memory_info")
                    cpu = info.get("cpu_times")
                    if memory is not None:
                        ollama_rss += memory.rss
                        ollama_found = True
                    if cpu is not None:
                        end_cpu[proc.pid] = float(cpu.user + cpu.system)
                except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            pass
        if ollama_found:
            self._ollama_rss_peak = max(self._ollama_rss_peak or 0, ollama_rss)
        if not self._ollama_cpu_start:
            self._ollama_cpu_start = dict(end_cpu)
        self._ollama_cpu_end = end_cpu

    def start(self):
        try:
            import psutil
            self._psutil = psutil
        except ImportError:
            return self
        self._sample()
        self._thread = threading.Thread(target=self._loop, name="tech-specs-resource-sampler", daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        while not self._stop.wait(self.interval_s):
            self._sample()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        self._sample()
        elapsed = max(time.perf_counter() - self._begin, 1e-9)
        python_cpu = max(0.0, time.process_time() - self._cpu_start)
        # % of *one logical CPU*; multithreaded workloads can exceed 100%.
        out = {
            "python_cpu_core_percent": round(100 * python_cpu / elapsed, 1),
            "python_rss_start_mb": self._mb(self._rss_start),
            "python_rss_end_mb": self._mb(self._rss_last),
            "python_rss_peak_mb": self._mb(self._rss_peak),
            "ollama_rss_peak_mb": self._mb(self._ollama_rss_peak),
            "ollama_cpu_core_percent": None,
            "resource_sampler": "psutil" if self._psutil is not None else "process_time_only",
        }
        if self._ollama_cpu_start and self._ollama_cpu_end:
            diff = sum(max(0.0, end - self._ollama_cpu_start.get(pid, end))
                       for pid, end in self._ollama_cpu_end.items())
            out["ollama_cpu_core_percent"] = round(100 * diff / elapsed, 1)
        return out


class RunTrace:
    """Collect times and counters for ONE request. No prompt/evidence content."""

    def __init__(self, output: str | Path, *, document: str | None, method: str,
                 model: str, rerank: bool, resource_sampler_factory=ResourceSampler):
        self.output = Path(output)
        self.request_id = uuid.uuid4().hex[:12]
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.metadata = {
            "document": document or "auto", "method": method, "model": model,
            "rerank": bool(rerank),
        }
        self.durations_ms: dict[str, float] = defaultdict(float)
        self.counts: Counter[str] = Counter()
        self.error_types: Counter[str] = Counter()
        self._sampler_factory = resource_sampler_factory
        self._t0 = 0.0
        self._sampler: ResourceSampler | None = None
        self._token = None
        self._root_span = None
        self._finalized = False
        self.record: dict[str, Any] | None = None

    def __enter__(self):
        configure_optional_otel_console()
        self._t0 = time.perf_counter()
        self._token = _ACTIVE.set(self)
        self._root_span = _span("request", self.metadata)
        self._root_span.__enter__()
        try:
            self._sampler = self._sampler_factory().start()
        except Exception:
            self._sampler = None
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.finish(error=exc)
        finally:
            if self._root_span is not None:
                self._root_span.__exit__(exc_type, exc, tb)
            if self._token is not None:
                _ACTIVE.reset(self._token)
        return False

    @contextmanager
    def stage(self, name: str, *, model_operation: bool = False) -> Iterator[None]:
        self.counts[name + "_operations"] += 1
        if model_operation:
            self.counts["model_operations"] += 1
        start = time.perf_counter()
        with _span(name, {"stage": name}):
            try:
                yield
            except BaseException as exc:
                self.error_types[type(exc).__name__] += 1
                raise
            finally:
                self.durations_ms[name] += (time.perf_counter() - start) * 1000

    def finish(self, *, status: str = "unknown", repairs: int = 0, answer_visible: bool | None = None, error=None) -> dict[str, Any]:
        if self._finalized:
            return self.record or {}
        self._finalized = True
        total_ms = round((time.perf_counter() - self._t0) * 1000, 2)
        resources = self._sampler.stop() if self._sampler is not None else {}
        stages = {key: round(val, 2) for key, val in sorted(self.durations_ms.items())}
        # Retrieval includes reranker scoring. Calculate *exclusive* retrieval.
        retrieval = stages.get("retrieval", 0)
        rerank = stages.get("reranking", 0)
        stages["retrieval_excluding_rerank"] = round(max(retrieval - rerank, 0), 2)
        accounted = sum(stages.get(n, 0) for n in ("retrieval", "generation", "claim_audit", "coverage", "repair"))
        stages["other_workflow"] = round(max(total_ms - accounted, 0), 2)
        state = "error" if error is not None else status
        record = {
            "schema_version": 1,
            "request_id": self.request_id,
            "started_utc": self.started_at,
            "metadata": dict(self.metadata),
            "status": state,
            "answer_visible": answer_visible,
            "stage_error_types": dict(sorted(self.error_types.items())),
            "exception_type": type(error).__name__ if error is not None else None,
            "total_ms": total_ms,
            "stages_ms": stages,
            "counts": dict(sorted(self.counts.items())),
            "repairs": int(repairs),
            "resources": resources,
            "note": "Logical model operations, not guaranteed individual HTTP calls; status != factual accuracy.",
        }
        self.record = record
        try:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            # One append per request (synchronized within a single process).
            with _FILE_LOCK:
                with self.output.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except (OSError, ValueError) as exc:
            record["write_error_type"] = type(exc).__name__
        return record


_FILE_LOCK = threading.Lock()


def current_trace() -> RunTrace | None:
    return _ACTIVE.get()


@contextmanager
def observed_stage(name: str, *, model_operation: bool = False):
    trace = current_trace()
    if trace is None:
        yield
    else:
        with trace.stage(name, model_operation=model_operation):
            yield


class ObservedRetriever:
    def __init__(self, wrapped: Any):
        self.wrapped = wrapped

    def search(self, query: str, top_k: int = 5, document: str | None = None):
        with observed_stage("retrieval"):
            return self.wrapped.search(query, top_k=top_k, document=document)


class ObservedScorer:
    def __init__(self, wrapped: Any):
        self.wrapped = wrapped
        self.model_name = getattr(wrapped, "model_name", type(wrapped).__name__)

    def score(self, query: str, passages: list[str]):
        with observed_stage("reranking"):
            return self.wrapped.score(query, passages)


class ObservedGenerator:
    def __init__(self, wrapped: Any):
        self.wrapped = wrapped

    def generate(self, question: str, hits: list[dict]):
        # TableFirstGenerator may bypass Ollama. Only count a model operation
        # *after* it actually chose its local_llm fallback.
        with observed_stage("generation"):
            try:
                return self.wrapped.generate(question, hits)
            finally:
                trace = current_trace()
                if trace is not None and self.wrapped.last_strategy == "local_llm":
                    trace.counts["model_operations"] += 1


class ObservedJudge:
    def __init__(self, wrapped: Any):
        self.wrapped = wrapped

    def judge(self, question, claim, source_by_id):
        with observed_stage("claim_audit", model_operation=True):
            return self.wrapped.judge(question, claim, source_by_id)


class ObservedCoverage:
    def __init__(self, wrapped: Any):
        self.wrapped = wrapped

    # Explicit 'hits' param: v5 graph checks inspect.signature(.check).
    def check(self, question, answer, hits=None):
        with observed_stage("coverage", model_operation=True):
            return self.wrapped.check(question, answer, hits=hits)


class ObservedRepair:
    def __init__(self, wrapped: Any):
        self.wrapped = wrapped

    def repair(self, question, hits, previous, feedback):
        with observed_stage("repair", model_operation=True):
            return self.wrapped.repair(question, hits, previous, feedback)


def summarize(record: dict[str, Any]) -> dict[str, Any]:
    """Safe subset to return in app JSON (not the raw external prompt)."""
    return {field: record[field] for field in
            ("request_id", "status", "answer_visible", "total_ms", "stages_ms", "counts", "repairs", "resources")}
