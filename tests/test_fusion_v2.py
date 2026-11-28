"""Image pipeline v2 decision rule (agents/fusion.fuse_image_v2) and its agreement with the calibration script."""
from __future__ import annotations

import pandas as pd

from agents.fusion import fuse
from agents.schemas import ToolVerdict

V2 = {"stats": {"image_modern": [0.0, 1.0], "image_bfree": [0.0, 1.0]}, "t_ai": 2.0, "t_ok": 0.5,
      "trufor": {"t_edit": 0.8, "min_area": 0.002, "max_area": 0.7, "min_conf": 0.5}}
CFG = {"image_v2": V2, "thresholds": {"image": {"t_lo": 0.1, "t_hi": 0.9}}, "weights": {}, "min_tool_confidence": 0.1,
       "spread_threshold": 0.35}


def det(name, original, whatsapp, crop):
    return ToolVerdict(tool_name=name, modality="image", score=0.5, confidence=0.5, explanation="",
                       raw_features={"logit_views": {"original": original, "whatsapp": whatsapp, "crop85": crop}})


def tru(score, flagged):
    return ToolVerdict(tool_name="image_trufor", modality="image", score=score, confidence=0.5, explanation="",
                       raw_features={"flagged": flagged, "edited_area": 0.05 if flagged else 0.0})


def run(*v):
    return fuse(list(v), "image", cfg=CFG)


def test_ai_generated_when_every_view_is_high():
    r = run(det("image_modern", 3.0, 2.6, 3.1), det("image_bfree", -1, -1, -1), tru(0.1, False))
    assert (r.verdict, r.detail) == ("synthetic", "ai_generated")
    assert not r.escalate


def test_max_over_detectors_lets_bfree_catch_what_modern_misses():
    r = run(det("image_modern", -1, -1, -1), det("image_bfree", 3.0, 2.5, 2.8), tru(0.1, False))
    assert r.detail == "ai_generated"


def test_unstable_across_views_is_inconclusive():
    # high on the original, clean after WhatsApp re-share: the v1 failure mode -> must not give a verdict
    r = run(det("image_modern", 3.0, 0.0, 2.5), det("image_bfree", -1, -1, -1), tru(0.1, False))
    assert (r.verdict, r.detail) == ("uncertain", "inconclusive")
    assert r.escalate
    assert any("UNSTABLE" in n for n in r.notes)


def test_localised_edit_is_ai_edited():
    r = run(det("image_modern", 0.0, 0.2, 0.1), det("image_bfree", 0.3, 0.1, 0.2), tru(0.95, True))
    assert (r.verdict, r.detail) == ("synthetic", "ai_edited")


def test_clean_image_is_no_traces_not_authentic_claim():
    r = run(det("image_modern", -1.0, -0.5, -0.8), det("image_bfree", 0.0, 0.1, -0.2), tru(0.1, False))
    assert (r.verdict, r.detail) == ("authentic", "no_traces")
    assert any("not proof" in n for n in r.notes)


def test_between_thresholds_is_inconclusive():
    r = run(det("image_modern", 1.0, 1.2, 1.1), det("image_bfree", 0, 0, 0), tru(0.1, False))
    assert r.detail == "inconclusive"


def test_provenance_overrides_detectors():
    prov = ToolVerdict(tool_name="image_provenance", modality="image", score=0.99, confidence=0.9, explanation="",
                       raw_features={"declared_ai": True, "hash_mismatch": False})
    r = run(det("image_modern", -1, -1, -1), det("image_bfree", -1, -1, -1), tru(0.1, False), prov)
    assert (r.verdict, r.detail) == ("synthetic", "declared_ai")


def test_provenance_with_hash_mismatch_is_inconclusive_and_referred():
    # a declared-AI manifest whose signed hash no longer matches the file must not give a clean "declared AI"
    prov = ToolVerdict(tool_name="image_provenance", modality="image", score=0.99, confidence=0.9, explanation="",
                       raw_features={"declared_ai": True, "hash_mismatch": True})
    r = run(det("image_modern", -1, -1, -1), det("image_bfree", -1, -1, -1), tru(0.1, False), prov)
    assert (r.verdict, r.detail) == ("uncertain", "inconclusive")
    assert r.escalate
    assert any("signed hash" in n for n in r.notes)


def _tiles(n):
    return ToolVerdict(tool_name="image_tiles", modality="image", score=n / 9, confidence=0.5, explanation="",
                       raw_features={"shaded": n, "t_tile": 1.6})


def test_many_shaded_tiles_turn_inconclusive_into_ai_generated():
    r = run(det("image_modern", 1.0, 1.2, 1.1), det("image_bfree", 0, 0, 0), tru(0.1, False), _tiles(3))
    assert (r.verdict, r.detail) == ("synthetic", "ai_generated")
    assert r.escalate and any("redrew" in n for n in r.notes)


def test_few_tiles_or_clear_images_are_unchanged():
    assert run(det("image_modern", 1.0, 1.2, 1.1), det("image_bfree", 0, 0, 0), tru(0.1, False), _tiles(2)).detail == "inconclusive"
    clean = run(det("image_modern", -1.0, -0.5, -0.8), det("image_bfree", 0.0, 0.1, -0.2), tru(0.1, False), _tiles(5))
    assert clean.detail == "no_traces"                      # the rule only acts on Inconclusive readings


def test_calibration_decide_matches_fusion():
    from training.calibrate_image_v2 import decide
    cases = [((3.0, 2.6, 3.1), (-1, -1, -1), 0.1, 0.0), ((3.0, 0.0, 2.5), (-1, -1, -1), 0.1, 0.0),
             ((0.0, 0.2, 0.1), (0.3, 0.1, 0.2), 0.95, 0.05), ((-1, -0.5, -0.8), (0, 0.1, -0.2), 0.1, 0.0),
             ((1.0, 1.2, 1.1), (0, 0, 0), 0.1, 0.0)]
    rows = []
    for m, b, ts, area in cases:
        rows.append({**{f"image_modern|{v}": x for v, x in zip(("original", "whatsapp", "crop85"), m)},
                     **{f"image_bfree|{v}": x for v, x in zip(("original", "whatsapp", "crop85"), b)},
                     "trufor_score": ts, "trufor_area": area})
    got = decide(pd.DataFrame(rows), {k: tuple(v) for k, v in V2["stats"].items()}, V2["t_ai"], V2["t_ok"], V2["trufor"])
    want = [run(det("image_modern", *m), det("image_bfree", *b), tru(ts, ts >= 0.8 and 0.002 <= area <= 0.7)).detail
            for m, b, ts, area in cases]
    assert list(got) == want


def test_mean_combine_matches_calibration_and_cancels_single_detector_false_alarm():
    """combine=mean: one detector alarming alone on a real photo is not enough; the app rule equals the calibration rule."""
    from training.calibrate_image_v2 import decide
    v2m = {**V2, "combine": "mean"}
    cfg = {**CFG, "image_v2": v2m}
    r = fuse([det("image_modern", 3.0, 3.0, 3.0), det("image_bfree", -1, -1, -1), tru(0.1, False)], "image", cfg=cfg)
    assert r.detail != "ai_generated"           # max would have said ai_generated
    cases = [((3.0, 3.0, 3.0), (-1, -1, -1)), ((3.0, 2.8, 3.2), (2.5, 2.6, 2.4)), ((0.0, 0.1, 0.2), (0.1, 0.0, 0.2))]
    rows = [{**{f"image_modern|{v}": x for v, x in zip(("original", "whatsapp", "crop85"), m)},
             **{f"image_bfree|{v}": x for v, x in zip(("original", "whatsapp", "crop85"), b)},
             "trufor_score": 0.1, "trufor_area": 0.0} for m, b in cases]
    got = decide(pd.DataFrame(rows), {k: tuple(v) for k, v in V2["stats"].items()}, V2["t_ai"], V2["t_ok"], V2["trufor"], "mean")
    want = [fuse([det("image_modern", *m), det("image_bfree", *b), tru(0.1, False)], "image", cfg=cfg).detail for m, b in cases]
    assert list(got) == want
