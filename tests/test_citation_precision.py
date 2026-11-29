"""Offline provenance tests, intentionally conservative about citation removal."""
import hashlib
from tech_specs.citation_precision import citation_presentation


def sample_state(status="coverage_review_recommended", quote_source="good"):
    sources = {"bad": "ADC register has a control field.",
               "other": "ADC FIFO can store samples.",
               "good": "The 12-bit conversion result is available in RESULT."}
    ids = list(sources)
    hits = [{"chunk": {"chunk_id": sid, "content": content, "document": "user-doc", "page": i}}
            for i, (sid, content) in enumerate(sources.items(), 1)]
    draft = "The ADC has 12-bit nominal resolution " + " ".join(f"[[{x}]]" for x in ids)
    hashes = {sid: hashlib.sha256(txt.encode()).hexdigest() for sid, txt in sources.items()}
    return {"status": status,
            "working_result": {"status": "citations_checked", "question": "What is ADC resolution?",
                               "draft": draft, "retrieval": {"hits": hits},
                               "citation_check": {"accepted": True, "cited_chunk_ids": ids}},
            "audits": [{"audit_status": "all_supported_by_local_judge",
                        "claims": [{"claim": "The ADC has 12-bit nominal resolution",
                                    "source_ids": ids,
                                    "source_sha256": hashes,
                                    "verdict": "supported",
                                    "quote_checks": [{"source_id": quote_source, "verbatim_found": True,
                                                      "quote": "12-bit conversion result"}]}]}]}


def test_only_quote_backed_source_is_displayed_original_untouched():
    state = sample_state()
    original = state["working_result"]["draft"]
    output = citation_presentation(state)
    assert output["applied"] is True
    assert output["cited_chunk_ids"] == ["good"]
    assert output["removed_chunk_ids"] == ["bad", "other"]
    assert output["answer"] == "The ADC has 12-bit nominal resolution [[good]]"
    assert state["working_result"]["draft"] == original


def test_rejected_quote_does_not_prune():
    output = citation_presentation(sample_state(quote_source="bad"))
    assert output["applied"] is False
    assert output["answer"] is None


def test_source_table_not_touched():
    assert citation_presentation(sample_state(status="source_table_checked"))["answer"] is None


def test_withheld_not_released():
    assert citation_presentation(sample_state(status="review_required"))["answer"] is None


def test_tampered_evidence_does_not_prune():
    state = sample_state()
    state["working_result"]["retrieval"]["hits"][-1]["chunk"]["content"] = "tampered"
    assert citation_presentation(state)["answer"] is None


def test_uncertain_audit_does_not_prune():
    state = sample_state()
    state["audits"][-1]["claims"][0]["verdict"] = "uncertain"
    assert citation_presentation(state)["answer"] is None
