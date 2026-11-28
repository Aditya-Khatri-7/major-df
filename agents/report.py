"""Report generator: structured JSON plus a deterministic human-readable summary. Every claim is citable."""
from __future__ import annotations

from pathlib import Path

from agents.common import model_versions
from agents.schemas import ForensicState, ToolVerdict

_PUBLIC_FEATURES = ("raw_logit", "n_windows", "coverage", "binoculars_score", "n_tokens", "artifacts_found",
                    "reflexion", "previous_score", "tta_views")


def _public_features(v: ToolVerdict) -> dict:
    out = {k: v.raw_features[k] for k in _PUBLIC_FEATURES if k in v.raw_features}
    if "gradcam_path" in v.raw_features:
        out["gradcam_file"] = Path(v.raw_features["gradcam_path"]).name
    return out


_STRENGTH_ORDER = {"strong": 0, "moderate": 1, "weak": 2}


DETAIL_WORDS = {"ai_generated": "AI-GENERATED", "ai_edited": "AI-EDITED (region shown on the evidence map)",
                "no_traces": "NO AI TRACES FOUND (not proof of authenticity)", "inconclusive": "INCONCLUSIVE",
                "declared_ai": "AI-GENERATED (declared in the file's Content Credentials)"}


def _summary(state: ForensicState, citations: list[str]) -> str:
    verdict = DETAIL_WORDS.get(state.get("verdict_detail") or "", (state["final_verdict"] or "uncertain").upper())
    confidence = (state["final_confidence"] or 0.0) * 100
    fused = state.get("fused_score")
    if state.get("modality") == "image":             # image score is a transformed z-score, not a probability (v2.display_prob)
        parts = [f"Assessed as {verdict} (decision strength {confidence:.0f}/100, not a probability"
                 + (f"; reading {fused:.2f}, AI threshold 0.50" if fused is not None else "") + ")."]
    else:
        parts = [f"Assessed as {verdict} (confidence {confidence:.0f}%"
                 + (f", fused P(synthetic)={fused:.2f}" if fused is not None else "") + ")."]
    f = state.get("forensics") or {}
    findings = sorted((x for x in f.get("findings", []) if x.get("direction") not in ("neutral", "experimental")),
                      key=lambda x: _STRENGTH_ORDER.get(x.get("strength"), 3))
    if findings:
        parts.append("Evidence: " + " ".join(f"[{i}] {x['text']}" for i, x in enumerate(findings[:3], 1)))
    detectors = [v for v in state["tool_verdicts"] if not v.error and v.tool_name != "image_provenance"]
    detail = state.get("verdict_detail")
    if detail in ("ai_generated", "no_traces", "inconclusive"):      # whole-image question: the edit localiser is not the evidence
        detectors = [v for v in detectors if v.tool_name != "image_trufor"] or detectors
    named = [v for v in detectors if v.tool_name not in ("image_tiles", "image_watermark")] or detectors
    strongest = max(named, key=lambda v: v.confidence, default=None)
    if strongest:
        parts.append(f"Strongest instrument reading: {strongest.explanation}")
    cov = next((v.raw_features.get("coverage") for v in state["tool_verdicts"] if v.tool_name == "text_dl" and not v.error), None)
    if cov is not None and cov < 0.999:
        parts.append(f"Coverage warning: the text is long, so the classifier read only about the first {cov:.0%} of it; "
                     "the rest was not examined.")
    if state["escalate_to_human"]:
        parts.append("Human review recommended.")
    # knowledge-base ids stay exact (citations must be traceable)
    readable = [f"earlier case {c.split(':', 1)[1][:8].upper()}" if c.startswith("case:") else c for c in citations]
    parts.append(f"Supporting sources: {', '.join(readable)}." if readable
                 else "No supporting evidence retrieved from the knowledge base.")
    return " ".join(parts)


def build_report(state: ForensicState) -> dict:
    evidence = state.get("retrieved_evidence", [])
    citations = sorted({e.source_id for e in evidence})
    report = {
        "job_id": state["job_id"],
        "modality": state["modality"],
        "final_verdict": state["final_verdict"],
        "verdict_detail": state.get("verdict_detail"),
        "final_confidence": state["final_confidence"],
        "fused_score": state.get("fused_score"),
        "escalate": state["escalate_to_human"],
        "verifier_notes": state.get("verifier_notes") or "",
        "reflexion_used": state.get("retries", 0) > 0,
        "tool_verdicts": [
            {"tool": v.tool_name, "score": round(v.score, 4), "confidence": round(v.confidence, 4),
             "explanation": v.explanation, "error": v.error, "features": _public_features(v)}
            for v in state["tool_verdicts"]
        ],
        "evidence": [e.model_dump() for e in evidence],
        "forensics": {k: (state.get("forensics") or {}).get(k)
                      for k in ("findings", "regions", "evidence_map_file", "detector_map_file", "hint_map_file", "maps", "c2pa")},
        "citations": citations,
        "summary": _summary(state, citations),
        "model_versions": model_versions(),
    }
    return {"report": report, "citations": citations}
