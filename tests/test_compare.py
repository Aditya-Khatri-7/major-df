"""Reference comparison (agents/image_agent/compare.py) and its API route."""
from __future__ import annotations

import uuid

import numpy as np
from PIL import Image, ImageDraw

from agents.image_agent.compare import compare_images


def _scene(seed=0, size=(600, 900)):
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 200, (size[1] // 30, size[0] // 30, 3), dtype=np.uint8)
    im = Image.fromarray(base).resize(size, Image.BICUBIC)
    d = ImageDraw.Draw(im)
    for i in range(40):                       # texture with corners, so the aligner has features
        x, y = rng.integers(0, size[0] - 40), rng.integers(0, size[1] - 40)
        d.rectangle([x, y, x + 30, y + 30], outline=tuple(int(v) for v in rng.integers(0, 255, 3)), width=3)
    return im


def test_same_picture_after_resharing_shows_no_change(tmp_path):
    orig = _scene()
    orig.save(tmp_path / "orig.png")
    w, h = orig.size
    orig.resize((w * 3 // 4, h * 3 // 4)).save(tmp_path / "copy.jpg", quality=60)
    r = compare_images(tmp_path / "copy.jpg", tmp_path / "orig.png", tmp_path / "map.png")
    assert r["regions"] == [] and r["changed_share"] == 0.0
    assert (tmp_path / "map.png").is_file()


def test_inserted_object_is_boxed(tmp_path):
    orig = _scene()
    orig.save(tmp_path / "orig.png")
    edited = orig.copy()
    ImageDraw.Draw(edited).ellipse([80, 300, 260, 700], fill=(230, 40, 40))   # a "person" added on the left
    edited.save(tmp_path / "edited.jpg", quality=85)
    r = compare_images(tmp_path / "edited.jpg", tmp_path / "orig.png", tmp_path / "map.png")
    assert r["regions"], "the inserted object must be found"
    s = 768 / 900                                                              # comparison runs at 768 px long side
    hit = any(b["x"] <= 170 * s <= b["x"] + b["w"] and b["y"] <= 500 * s <= b["y"] + b["h"] for b in r["regions"])
    assert hit


def test_compare_route_404_for_unknown_job():
    from fastapi.testclient import TestClient

    from api.main import app
    c = TestClient(app)
    assert c.get(f"/jobs/{uuid.uuid4()}/compare-map").status_code == 404


def test_hint_map_route_404_for_unknown_job():
    from fastapi.testclient import TestClient

    from api.main import app
    assert TestClient(app).get(f"/jobs/{uuid.uuid4()}/hint-map").status_code == 404


def test_unrelated_pictures_are_not_compared(tmp_path):
    rng = np.random.default_rng(3)
    Image.fromarray(rng.integers(0, 255, (600, 400, 3), dtype=np.uint8)).save(tmp_path / "a.png")
    Image.new("RGB", (400, 600), (30, 120, 200)).save(tmp_path / "b.png")
    r = compare_images(tmp_path / "a.png", tmp_path / "b.png", tmp_path / "map.png")
    assert r["same_scene"] is False


def test_partly_read_long_text_caps_confidence_and_refers():
    from agents.schemas import ToolVerdict
    from agents.verifier_agent import run_verifier
    tv = [ToolVerdict(tool_name="text_dl", modality="text", score=0.02, confidence=0.95, explanation="x",
                      raw_features={"coverage": 0.21})]
    out = run_verifier({"modality": "text", "input_ref": " ".join(["word"] * 4000), "tool_verdicts": tv,
                        "retrieved_evidence": [], "retries": 0, "job_id": "j"})
    if out["final_verdict"] != "uncertain":
        assert out["final_confidence"] <= 0.21 and out["escalate_to_human"]
        assert "Only about 21%" in out["verifier_notes"]
