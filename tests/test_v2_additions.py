"""Additions of 25-26 Nov: readable view names, detector map, image fingerprint, summary rule, v2 failure handling,
same-picture case lookup. None of these tests loads a model."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from agents.schemas import ToolVerdict


def _img(seed=0, size=(256, 192)):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(base).resize(size, Image.BICUBIC)      # smooth, photo-like structure


def test_view_names_are_readable():
    from agents.image_agent.v2 import view_text
    t = view_text({"original": 1.0, "whatsapp": 2.0, "crop85": 3.0})
    assert "re-shared copy (WhatsApp-like" in t and "85% centre crop" in t and "whatsapp 2" not in t


def test_detector_map_shades_only_tiles_above_threshold(tmp_path):
    from agents.image_agent.v2 import render_detector_map
    tiles = np.array([[0.0, 2.0, 0.5], [1.0, 0.2, 3.0], [-1.0, 0.0, 1.59]], np.float32)
    n = render_detector_map(_img(), tiles, 1.6, tmp_path / "m.png")
    assert n == 2 and (tmp_path / "m.png").exists()
    assert render_detector_map(_img(), np.zeros((3, 3), np.float32), 1.6, tmp_path / "e.png") == 0


def test_fingerprint_survives_resharing_and_separates_different_pictures():
    from rag.image_hash import hamming, phash
    a = _img(1, (640, 480))
    b = io.BytesIO()
    small = a.copy()
    small.thumbnail((320, 320))
    small.save(b, "JPEG", quality=70)
    copy = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    assert hamming(phash(a), phash(copy)) <= 6
    assert hamming(phash(a), phash(_img(2, (640, 480)))) > 6


def test_summary_names_detectors_not_edit_localiser_for_whole_image_verdicts():
    from agents.report import _summary
    state = {"verdict_detail": "ai_generated", "final_verdict": "synthetic", "final_confidence": 0.6, "fused_score": 0.7,
             "forensics": {}, "escalate_to_human": False,
             "tool_verdicts": [ToolVerdict(tool_name="image_trufor", modality="image", score=0.01, confidence=0.95, explanation="TruFor X"),
                               ToolVerdict(tool_name="image_modern", modality="image", score=0.8, confidence=0.6, explanation="SwinV2 Y")]}
    s = _summary(state, ["case:0123456789abcdef", "image_v2_detector_map"])
    assert "SwinV2 Y" in s and "TruFor X" not in s
    assert "earlier case 01234567" in s and "image_v2_detector_map" in s      # knowledge-base ids stay exact


def test_v2_failure_never_falls_back_to_old_face_tools(monkeypatch, tmp_path):
    from agents.image_agent import agent, v2
    from config import settings
    monkeypatch.setattr(settings, "image_pipeline", "v2")
    monkeypatch.setattr("agents.calibration.load_calibration", lambda: {"image_v2": {"t_ai": 1.0}})
    monkeypatch.setattr(v2, "analyse", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(agent, "_runners", lambda: (_ for _ in ()).throw(AssertionError("old tools must not run")))
    p = tmp_path / "input.png"
    _img().save(p)
    out = agent.run_image_agent({"input_ref": str(p), "modality": "image", "job_id": "x"})
    assert len(out["tool_verdicts"]) == 1 and out["tool_verdicts"][0].error


def test_same_picture_lookup_finds_reshared_copy(monkeypatch, tmp_path):
    from rag import retriever
    from rag.image_hash import phash
    a = _img(3, (640, 480))
    pa = tmp_path / "a.png"
    a.save(pa)

    class FakeCases:
        def count(self):
            return 2

        def get(self, where, include):
            return {"metadatas": [{"job_id": "old-1", "modality": "image", "label": "synthetic", "verdict_detail": "ai_generated",
                                   "verified": False, "image_pipeline": "v2", "phash": phash(a)},
                                  {"job_id": "old-2", "modality": "image", "label": "authentic", "phash": phash(_img(4, (640, 480)))}]}
    monkeypatch.setattr(retriever, "get_cases", lambda: FakeCases())
    hits = retriever.same_image_hits(str(pa), "new-job")
    assert [h.source_id for h in hits] == ["case:old-1"]
    assert "ai_generated" in hits[0].content_snippet and hits[0].similarity_score >= 0.9


def test_detector_map_route_404_for_unknown_job():
    from fastapi.testclient import TestClient

    from api import main
    r = TestClient(main.app).get("/jobs/00000000-0000-0000-0000-000000000000/detector-map")
    assert r.status_code == 404


def test_same_text_lookup_is_exact_after_normalisation(monkeypatch):
    from rag import retriever
    from rag.case_memory import text_fingerprint
    assert text_fingerprint("Hello   World\n") == text_fingerprint("hello world")
    assert text_fingerprint("hello world") != text_fingerprint("hello world!")

    class FakeCases:
        def count(self):
            return 1

        def get(self, where, include):
            return {"metadatas": [{"job_id": "old-t", "modality": "text", "label": "synthetic", "text_hash": text_fingerprint("Some text here.")}]}
    monkeypatch.setattr(retriever, "get_cases", lambda: FakeCases())
    assert [h.source_id for h in retriever.same_text_hits("some  TEXT here.", "new")] == ["case:old-t"]
    assert retriever.same_text_hits("other text", "new") == []


def test_verifier_reports_changed_answer_for_same_content():
    from agents.schemas import RetrievedEvidence
    from agents.verifier_agent import run_verifier
    tv = [ToolVerdict(tool_name="text_dl", modality="text", score=0.95, confidence=0.9, explanation="x")]
    ev = [RetrievedEvidence(source_id="case:old",
                            content_snippet="Same text examined before: earlier finding 'authentic'; not confirmed by a person.",
                            similarity_score=1.0, evidence_type="case_study", verified=False, label="authentic")]
    out = run_verifier({"modality": "text", "input_ref": " ".join(["word"] * 300), "tool_verdicts": tv, "retrieved_evidence": ev,
                        "retries": 0, "job_id": "j"})
    assert "Earlier examination of the same content (case:old) gave 'authentic'" in out["verifier_notes"]


def test_input_gates_small_image_and_non_latin_text(tmp_path):
    from agents.verifier_agent import _input_gate
    small = tmp_path / "s.png"
    _img(5, (64, 48)).save(small)
    ok = tmp_path / "ok.png"
    _img(5, (640, 480)).save(ok)
    assert "too small" in _input_gate({"modality": "image", "input_ref": str(small)})
    assert _input_gate({"modality": "image", "input_ref": str(ok)}) is None
    hindi = "यह एक परीक्षण वाक्य है जिसे यह जाँचने के लिए लिखा गया है कि प्रणाली हिंदी पाठ को कैसे संभालती है"
    assert "non-Latin" in _input_gate({"modality": "text", "input_ref": hindi})
    assert _input_gate({"modality": "text", "input_ref": "This is a normal English sentence with enough letters in it. " * 3}) is None


def test_small_image_gives_inconclusive_even_with_high_detector_scores(tmp_path):
    from agents.verifier_agent import run_verifier
    small = tmp_path / "s.png"
    _img(6, (64, 48)).save(small)
    tv = [ToolVerdict(tool_name="image_modern", modality="image", score=0.99, confidence=0.9, explanation="x",
                      raw_features={"logit_views": {"original": 9.0, "whatsapp": 9.0, "crop85": 9.0}})]
    out = run_verifier({"modality": "image", "input_ref": str(small), "tool_verdicts": tv, "retrieved_evidence": [], "retries": 0, "job_id": "j"})
    assert out["final_verdict"] == "uncertain" and out["escalate_to_human"] and "too small" in out["verifier_notes"]


def test_input_gate_extreme_shape(tmp_path):
    from agents.verifier_agent import _input_gate
    strip = tmp_path / "strip.png"
    _img(7, (3000, 200)).save(strip)
    assert "Unusual image shape" in _input_gate({"modality": "image", "input_ref": str(strip)})


def test_content_credentials_chain_is_followed():
    """The team's Gemini file declares AI only in earlier (ingredient) manifests; the outer one says 'added visible watermark'."""
    import pytest

    from agents.image_agent.forensics import c2pa_manifest
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "demo_samples" / "v2" / "team_gemini_image.png"
    if not p.exists():
        pytest.skip("demo image not present")
    r = c2pa_manifest(str(p))
    assert r and r["declared_ai"] and "ChatGPT" in r["generators"]
    assert "Recorded history" in r["findings"][0]["text"]


def test_visible_watermark_turns_unclear_reading_into_ai_generated():
    from agents.fusion import fuse
    v2cfg = {"stats": {"image_modern": [0.0, 1.0]}, "t_ai": 2.0, "t_ok": 0.5, "combine": "mean",
             "trufor": {"t_edit": 0.8, "min_area": 0.002, "max_area": 0.7, "min_conf": 0.5}}
    cfg = {"image_v2": v2cfg, "thresholds": {"image": {"t_lo": 0.1, "t_hi": 0.9}}, "weights": {},
           "min_tool_confidence": 0.1, "spread_threshold": 0.35}
    det = ToolVerdict(tool_name="image_modern", modality="image", score=0.5, confidence=0.5, explanation="",
                      raw_features={"logit_views": {"original": 1.0, "whatsapp": 1.0, "crop85": 1.0}})
    assert fuse([det], "image", cfg=cfg).detail == "inconclusive"
    wm = ToolVerdict(tool_name="image_watermark", modality="image", score=0.95, confidence=0.85, explanation="", raw_features={"found": True})
    r = fuse([det, wm], "image", cfg=cfg)
    assert r.detail == "ai_generated" and any("Visible Gemini watermark" in n for n in r.notes)


def test_sparkle_rule_requires_position_and_size():
    from agents.image_agent.watermark import sparkle_found
    assert sparkle_found({"score": 0.9, "center_from_corner": [0.134, 0.133], "size": 0.057})
    assert not sparkle_found({"score": 0.9, "center_from_corner": [0.30, 0.133], "size": 0.057})
    assert not sparkle_found({"score": 0.6, "center_from_corner": [0.134, 0.133], "size": 0.057})
