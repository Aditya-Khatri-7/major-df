"""Image agent: runs the enabled image tools and returns their verdicts."""
from __future__ import annotations

import os
from pathlib import Path

from agents.common import IMAGE_TOOL_NAMES, log, run_tool
from agents.schemas import ForensicState, ToolVerdict
from config import settings
from observability import log_event


def _runners() -> dict:
    from agents.image_agent.tools import clip_probe, dl_classifier, edit_localizer, general_probe, modern_detector, vlm_judge

    return {"dl": dl_classifier.score_image, "clip": clip_probe.score_image, "general": general_probe.score_image,
            "modern": modern_detector.score_image, "edit": edit_localizer.score_image, "vlm": vlm_judge.score_image}


SCOPE_THRESHOLD = 0.5
FACE_TOOLS = {"dl", "clip"}           # trained only on face photos / crops


def _face_probability(path: str):
    try:
        from agents.image_agent.scope import face_probability
        return face_probability(path)
    except Exception as exc:                              # guard must never break the pipeline
        log_event(log, "scope_check_failed", error=f"{type(exc).__name__}: {exc}")
        return None


def _forensic_evidence(path: str):
    if os.environ.get("SKIP_FORENSICS"):                  # offline scoring scripts only need the tool verdicts
        return None
    try:
        from agents.image_agent import forensics
        return forensics.analyse(path, out_dir=str(Path(path).parent))
    except Exception as exc:                              # evidence is additive; it must never break the verdict
        log_event(log, "forensics_failed", error=f"{type(exc).__name__}: {exc}")
        return None


def run_image_agent(state: ForensicState) -> dict:
    path = state["input_ref"]
    if settings.image_pipeline == "v2":
        from agents.calibration import load_calibration
        from agents.image_agent import v2
        cfg = load_calibration()
        if cfg.get("image_v2"):
            try:
                verdicts, evidence = v2.analyse(path, cfg["image_v2"], out_dir=str(Path(path).parent))
                return {"tool_verdicts": verdicts, "forensics": evidence}
            except Exception as exc:
                # Never answer with the old face-swap tools instead: they failed on modern images (mid-semester demo).
                # An error verdict makes the verifier return Inconclusive and refer the case to a person.
                log_event(log, "image_v2_failed", error=f"{type(exc).__name__}: {exc}")
                return {"tool_verdicts": [ToolVerdict.failure(
                    "image_modern", "image", f"The image pipeline could not run ({type(exc).__name__}); no verdict is given.")],
                    "forensics": None}
        else:
            log_event(log, "image_v2_not_calibrated", hint="run python training/calibrate_image_v2.py")
    runners = _runners()
    verdicts = []
    face_p = _face_probability(path)
    out_of_scope = face_p is not None and face_p < SCOPE_THRESHOLD
    if out_of_scope:
        log_event(log, "image_out_of_scope", face_probability=round(face_p, 3))
    face_path = path
    if not out_of_scope and any(k in FACE_TOOLS for k in settings.image_tools):
        from agents.image_agent.face_crop import crop_face_if_needed
        face_path = crop_face_if_needed(path) or path           # face tools expect a tight face crop, not a full photo
    for key in settings.image_tools:
        if key == "general" and not out_of_scope:
            continue                      # face photos are judged by the face-deepfake tools only
        if out_of_scope and key in FACE_TOOLS:
            verdicts.append(ToolVerdict.failure(
                IMAGE_TOOL_NAMES[key], "image",
                f"Not used: no face photo detected (face probability {face_p:.2f}). This detector is trained on face "
                "deepfakes; the general AI-image probe judges non-face images instead."))
            continue
        fn = runners.get(key)
        if fn is None:
            log_event(log, "unknown_image_tool", tool=key)
            continue
        verdicts.append(run_tool(IMAGE_TOOL_NAMES[key], "image", fn, face_path if key in FACE_TOOLS else path))
    evidence = _forensic_evidence(path)
    c2 = (evidence or {}).get("c2pa") or {}
    if c2.get("declared_ai"):
        who = ", ".join(c2.get("generators") or []) or "an AI tool"
        verdicts.append(ToolVerdict(
            tool_name="image_provenance", modality="image", score=0.99, confidence=0.9,
            explanation=f"Content Credentials declare AI generation ({who}); signature state: {c2.get('valid')}.",
            raw_features={"declared_ai": True, "signature_state": c2.get("valid"), "hash_mismatch": bool(c2.get("hash_mismatch"))}))
    return {"tool_verdicts": verdicts, "forensics": evidence}
