"""RAG layer 3: case memory. Every analysed job is stored; human corrections mark it verified.

Only tool explanations and the verdict are embedded, never the raw analysed content.
"""
from __future__ import annotations

from agents.schemas import ForensicState
from config import settings  # module level: a lazy import here could pick up TruFor's config.py while it loads
from rag.store import get_cases


def case_document(state: ForensicState) -> str:
    lines = [f"{state['modality']} case. Verdict: {state.get('final_verdict')}."]
    for v in state.get("tool_verdicts", []):
        if not v.error:
            lines.append(f"{v.tool_name}: {v.explanation[:160]}")
    return " ".join(lines)


def text_fingerprint(text: str) -> str:
    """Exact-duplicate fingerprint of a text: NFKC, lower case, whitespace collapsed, SHA-256."""
    import hashlib
    import unicodedata
    norm = " ".join(unicodedata.normalize("NFKC", text).lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def add_case(state: ForensicState) -> None:
    if not state.get("final_verdict"):
        return
    meta = {"job_id": state["job_id"], "modality": state["modality"], "label": state["final_verdict"],
            "verified": False, "fused_score": float(state.get("fused_score") or 0.0)}
    if state["modality"] == "text":
        meta["text_hash"] = text_fingerprint(state["input_ref"])
    if state["modality"] == "image":
        # Fingerprint of the picture itself, so a later upload of the same picture (or a re-shared copy) is recognised
        # (rag/image_hash.py, robustness in eval/phash_study.py). Also record which image system gave the verdict.
        meta["image_pipeline"] = settings.image_pipeline
        meta["verdict_detail"] = state.get("verdict_detail") or ""
        try:
            from PIL import Image

            from rag.image_hash import phash
            with Image.open(state["input_ref"]) as im:
                meta["phash"] = phash(im)
        except Exception:
            pass
    get_cases().upsert(ids=[state["job_id"]], documents=[case_document(state)], metadatas=[meta])


def apply_correction(job_id: str, label: str) -> bool:
    """Mark a stored case as human-verified with the corrected label. False if the case is unknown."""
    col = get_cases()
    existing = col.get(ids=[job_id])
    if not existing["ids"]:
        return False
    meta = dict(existing["metadatas"][0])
    meta.update({"label": label, "verified": True})
    col.update(ids=[job_id], metadatas=[meta])
    return True
