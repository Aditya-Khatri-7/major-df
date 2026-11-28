"""Verifier / critic node: fuses tool verdicts, checks disagreement, decides on Reflexion and escalation.

RAG never changes the score. Its only effect on the decision: a *human-verified* case neighbour
(similarity >= 0.85) that contradicts the verdict forces escalation to a human.
"""
from __future__ import annotations

from agents.common import JUDGE_TOOLS, log
from agents.fusion import fuse
from agents.schemas import ForensicState
from config import settings
from observability import log_event

NEIGHBOUR_SIMILARITY = 0.85
SOLE_DETECTOR_TOOLS = {"image_general"}      # the designated detector for out-of-scope (non-face) images
SOLE_DETECTOR_MIN_CONFIDENCE = 0.5            # a lone detector must be this sure to skip the human review
SOLE_DETECTOR_CONFIDENCE_CAP = 0.8


def _judge_can_retry(state: ForensicState) -> bool:
    judge = JUDGE_TOOLS[state["modality"]]
    has_working_judge = any(v.tool_name == judge and not v.error for v in state["tool_verdicts"])
    return has_working_judge and settings.llm_configured


MIN_IMAGE_SIDE = 200          # eval/results/system_test_ft2.csv: below 200 px 38% correct and 14% confidently wrong (21 images)
MAX_ASPECT = 4.0              # system test images reach 2.8 : 1; nothing beyond that was ever measured
MIN_LATIN_SHARE = 0.5         # the text tools were trained on English (HC3, MAGE, RAID)


def _input_gate(state: ForensicState) -> str | None:
    """Return a reason when the input is outside what the tools can judge, else None."""
    if state["modality"] == "image":
        try:
            from PIL import Image
            with Image.open(state["input_ref"]) as im:
                short, long_ = min(im.size), max(im.size)
        except Exception:
            return None
        if short < MIN_IMAGE_SIDE:
            return (f"Image too small to judge: its shorter side is {short} px (minimum {MIN_IMAGE_SIDE} px); the detectors "
                    "were measured on larger images. Please submit the original, full-size file.")
        if long_ / short > MAX_ASPECT:
            return (f"Unusual image shape ({long_ / short:.1f} : 1); the detectors were only measured on images up to "
                    f"{MAX_ASPECT:.0f} : 1 (test images reach 2.8 : 1), so no verdict is given. Please submit an uncropped original.")
        return None
    letters = [c for c in state["input_ref"] if c.isalpha()]
    if len(letters) >= 40:
        latin = sum(1 for c in letters if ord(c) < 0x250) / len(letters)
        if latin < MIN_LATIN_SHARE:
            return ("The text is mostly in a non-Latin script; the text detectors were trained on English, so no verdict "
                    "is given for this language.")
    return None


def run_verifier(state: ForensicState) -> dict:
    modality = state["modality"]
    n_words = len(state["input_ref"].split()) if modality == "text" else 0
    result = fuse(state["tool_verdicts"], modality, n_words, retries=state.get("retries", 0))

    notes = list(result.notes)
    verdict, escalate, confidence = result.verdict, result.escalate, result.confidence

    # Non-face images: the face tools are skipped by design, so one detector is the intended configuration, not a failure.
    if (len(result.usable) == 1 and result.usable[0] in SOLE_DETECTOR_TOOLS and verdict != "uncertain"
            and confidence >= SOLE_DETECTOR_MIN_CONFIDENCE):
        escalate = False
        confidence = min(confidence, SOLE_DETECTOR_CONFIDENCE_CAP)
        notes.append("Single designated detector for this image type; verdict is decisive, so no mandatory human review.")

    # Input gates: inputs the tools cannot judge get Inconclusive and a referral, whatever the scores say (edge-case test
    # 26 Nov: a 64 x 48 image and 3000 x 200 strips were called AI-generated; Hindi text was called authentic).
    gate = _input_gate(state)
    detail = result.detail
    if gate and detail != "declared_ai":
        verdict, confidence, escalate, detail = "uncertain", 0.0, True, ("inconclusive" if modality == "image" else detail)
        notes.insert(0, gate)                  # first note: the referral box on the web page shows it

    # Long text read only partly (classifier window limit): a 4,000-word text read to 21% showed "confidence 95%" (27 Nov).
    cov = next((v.raw_features.get("coverage") for v in state["tool_verdicts"] if v.tool_name == "text_dl" and not v.error), None)
    if modality == "text" and cov is not None and cov < 0.9 and verdict != "uncertain":
        confidence = min(confidence, round(cov, 2))
        escalate = True
        notes.append(f"Only about {cov:.0%} of this long text was read by the classifier; confidence is capped at that share "
                     "and the rest should be checked by a person.")

    for ev in state.get("retrieved_evidence", []):
        # Unconfirmed earlier examination of the SAME content (picture fingerprint or exact text): report any change of
        # answer openly. This is the consistency check behind the "same image, different answer" complaint.
        same_content = ev.evidence_type == "case_study" and ev.content_snippet.startswith("Same ")
        if same_content and not ev.verified and ev.label in ("authentic", "synthetic", "uncertain") and ev.label != verdict:
            notes.append(f"Earlier examination of the same content ({ev.source_id}) gave '{ev.label}', now '{verdict}' "
                         "(earlier result not confirmed by a person).")
        if ev.evidence_type != "case_study" or not ev.verified or ev.similarity_score < NEIGHBOUR_SIMILARITY:
            continue
        if ev.label in ("authentic", "synthetic") and verdict in ("authentic", "synthetic"):
            if ev.label != verdict:
                escalate = True
                notes.append(f"Contradicts verified case {ev.source_id} (human label: {ev.label}).")
            else:
                notes.append(f"Consistent with verified case {ev.source_id}.")

    needs_reflexion = result.needs_reflexion and settings.enable_reflexion and not gate   # a gated input is not re-judged
    if needs_reflexion and not _judge_can_retry(state):
        needs_reflexion = False
        notes.append("Reflexion skipped: no working judge tool available.")

    log_event(log, "verifier_done", job_id=state["job_id"], fused=result.fused, verdict=verdict,
              spread=round(result.spread, 3), escalate=escalate, needs_reflexion=needs_reflexion)
    return {
        "fused_score": result.fused,
        "final_verdict": verdict,
        "final_confidence": round(confidence, 4),
        "escalate_to_human": escalate,
        "verifier_notes": " | ".join(notes) if notes else "Tools in agreement.",
        "needs_reflexion": needs_reflexion,
        "verdict_detail": detail,
    }
