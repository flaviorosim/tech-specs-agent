"""Conservative post-audit citation pruning for presentation only.

Only claims approved by the local judge, with verbatim source quotes, are
eligible. The original working_result/report/audits are NEVER modified.
This does NOT establish semantic entailment or independent factual correctness.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from tech_specs.faithfulness import get_claims, quote_matches

_VISIBLE = frozenset({"local_checks_passed", "coverage_review_recommended"})
_CITATION = re.compile(r"\[\[([^\[\]\n]+)\]\]")
_MISSING = "Information not established by the supplied evidence:"


def citation_presentation(state: dict[str, Any]) -> dict[str, Any]:
    """Return optional cleaner answer plus provenance diagnostics.

    A cited source is pruned only when *another* cited source has a verifiable
    quote attached to the same accepted claim. Never drop the final citation;
    never touch withheld answers or deterministic table routes.
    """
    output = {"applied": False, "answer": None, "cited_chunk_ids": [],
              "removed_chunk_ids": [], "reason": "not_applicable",
              "per_claim": [], "verification_scope": "local-judge verbatim quote attribution, not independent proof"}
    if state.get("status") not in _VISIBLE:
        return output
    work = state.get("working_result") or {}
    audits = state.get("audits") or []
    if not audits or audits[-1].get("audit_status") != "all_supported_by_local_judge":
        return output
    if work.get("status") != "citations_checked" or not work.get("citation_check", {}).get("accepted"):
        return output
    try:
        claims = get_claims(work)
    except (ValueError, KeyError, TypeError):
        return output
    checks = audits[-1].get("claims") or []
    if len(checks) != len(claims):
        return output
    chunks = {h["chunk"]["chunk_id"]: h["chunk"] for h in work["retrieval"]["hits"]}
    kept_by_claim = []
    per_claim = []
    for claim, check in zip(claims, checks):
        if check.get("verdict") != "supported" or check.get("claim") != claim.text:
            return output
        if list(claim.source_ids) != check.get("source_ids"):
            return output
        # A stale or altered chunk must never qualify for quote-backed pruning.
        expected_hashes = check.get("source_sha256") or {}
        if any(hashlib.sha256(str(chunks[s]["content"]).encode("utf-8")).hexdigest()
               != expected_hashes.get(s) for s in claim.source_ids):
            return output
        quoted = set()
        for item in check.get("quote_checks") or []:
            sid = item.get("source_id")
            if sid not in claim.source_ids:
                return output
            if (item.get("verbatim_found") is True and
                    quote_matches(item.get("quote", ""), str(chunks[sid]["content"]))):
                quoted.add(sid)
        if not quoted:
            return output
        kept = [s for s in claim.source_ids if s in quoted]
        kept_by_claim.append(kept)
        per_claim.append({"claim": claim.text, "kept": kept,
                          "dropped": [s for s in claim.source_ids if s not in quoted]})
    # Reconstruct paragraphs by keeping each original claim's text, with
    # exactly the selected citations. Preserve an explicit missing-info notice.
    paragraphs = []
    i = 0
    for paragraph in re.split(r"\n\s*\n", str(work["draft"]).strip()):
        paragraph = paragraph.strip()
        if paragraph.startswith(_MISSING):
            paragraphs.append(paragraph)
        elif paragraph:
            if i >= len(claims) or _CITATION.sub("", paragraph).strip() != claims[i].text:
                return output
            paragraphs.append(claims[i].text + " " + " ".join(f"[[{s}]]" for s in kept_by_claim[i]))
            i += 1
    if i != len(claims):
        return output
    original_ids = list(work["citation_check"].get("cited_chunk_ids") or [])
    new_ids = list(dict.fromkeys(s for group in kept_by_claim for s in group))
    removed = [s for s in original_ids if s not in new_ids]
    output.update({"applied": bool(removed), "answer": "\n\n".join(paragraphs),
                   "cited_chunk_ids": new_ids, "removed_chunk_ids": removed,
                   "reason": "quote_backed_pruning" if removed else "all_sources_quote_backed",
                   "per_claim": per_claim})
    return output
