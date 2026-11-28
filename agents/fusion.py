"""Score fusion and verdict logic. Pure functions, no I/O, shared by the live pipeline and the offline benchmark.

    usable   = tools that did not error and have confidence >= min_tool_confidence
    weight_i = base_weight[tool] * length_factor(tool, n_words) * confidence_i
    fused    = sum(weight_i * score_i) / sum(weight_i)
    spread   = max(score) - min(score) over usable tools
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from agents.calibration import load_calibration, sigmoid
from agents.schemas import ToolVerdict


SHORT_TEXT_WORDS = 60


def length_factor(tool_name: str, n_words: int) -> float:
    """Down-weight tools that are unreliable on short text (text modality only)."""
    if tool_name == "text_slm":
        return 0.5 if n_words < 100 else 1.0
    if tool_name == "text_dl":
        return 0.7 if n_words < 50 else 1.0
    return 1.0


@dataclass
class FusionResult:
    fused: Optional[float]
    spread: float
    usable: list[str]
    weights: dict[str, float]
    verdict: str
    confidence: float
    escalate: bool
    needs_reflexion: bool
    notes: list[str] = field(default_factory=list)
    detail: Optional[str] = None


V2_TOOLS = {"image_modern", "image_modern3", "image_bfree", "image_commfor", "image_clip2"}


# Shaded detector-map tiles that turn an Inconclusive image into AI-generated. 4 -> 3 on 28 Nov: validation real photos
# called AI-generated <= 2.9%, test sets +0 real (eval/tile_rule_check.py, eval/compare_tile_rule.py).
TILE_RULE_MIN = 3


def fuse_image_v2(verdicts: list[ToolVerdict], cfg: dict) -> FusionResult:
    """Image pipeline v2 decision (agents/image_agent/v2.py). Thresholds in calibration.json 'image_v2'.

        per view: mean (or max) z over detectors;  S = median over the 3 views;  stability = every view agrees
        AI-generated   S >= t_ai and no view below t_ok
        AI-edited      TruFor flags a manipulated region (and the detectors do not say AI-generated)
        No AI traces   S <= t_ok, no view >= t_ai, TruFor not flagged
        Inconclusive   everything else, including answers that change between the original and a re-shared copy
    """
    from agents.image_agent.v2 import combined, view_text
    c2 = cfg["image_v2"]
    det = {v.tool_name: v for v in verdicts if v.tool_name in V2_TOOLS and not v.error and "logit_views" in v.raw_features}
    tru = next((v for v in verdicts if v.tool_name == "image_trufor" and not v.error), None)
    notes = [f"Excluded (error): {v.tool_name}." for v in verdicts if v.error]
    if not det:
        return FusionResult(None, 0.0, [], {}, "uncertain", 0.0, True, False, notes + ["No usable detector."], "inconclusive")
    c = combined(c2, {k: v.raw_features["logit_views"] for k, v in det.items()})
    s, lo, hi = c["median"], min(c["per_view"].values()), max(c["per_view"].values())
    t_ai, t_ok = c2["t_ai"], c2["t_ok"]
    edited = bool(tru and tru.raw_features.get("flagged"))
    notes.append("Detector reading per version of the image (z vs real photos): "
                 + view_text(c["per_view"]) + f"; AI threshold {t_ai:.2f}, clear threshold {t_ok:.2f}.")
    if s >= t_ai and lo > t_ok:
        verdict, detail = "synthetic", "ai_generated"
        conf = min(0.95, 0.6 + 0.1 * (lo - t_ai))
    elif edited and s < t_ai:
        verdict, detail = "synthetic", "ai_edited"
        conf = min(0.9, 0.5 + 0.4 * tru.score)
        notes.append("A manipulated region was localised; see the evidence map.")
    elif s <= t_ok and hi < t_ai and not edited:
        verdict, detail = "authentic", "no_traces"
        conf = min(0.9, 0.5 + 0.1 * (t_ok - hi))
        notes.append("No AI traces found by these detectors. This is not proof of authenticity: unseen generators and tiny edits can be missed.")
    else:
        verdict, detail, conf = "uncertain", "inconclusive", 0.0
        if hi >= t_ai and lo <= t_ok:
            notes.append("UNSTABLE: the answer changes between the original and a re-shared / cropped copy, so no verdict is given.")
        else:
            notes.append("The reading lies between the clear and the AI thresholds.")
    fused = 1.0 / (1.0 + math.exp(-1.5 * (s - t_ai)))
    usable = list(det) + (["image_trufor"] if tru else [])
    res = FusionResult(fused, c["spread"], usable, {k: 1.0 for k in usable}, verdict, round(conf, 4),
                       verdict == "uncertain", False, notes, detail)
    tiles = next((v for v in verdicts if v.tool_name == "image_tiles" and not v.error), None)
    if tiles is not None and res.detail == "inconclusive" and int(tiles.raw_features.get("shaded", 0)) >= TILE_RULE_MIN:
        # eval/tile_rule_check.py (validation only): Inconclusive + >= 3 of 9 tiles above t_tile -> AI-generated (k=4 numbers:) raises
        # validation AI caught 86.8% -> 89.6% (OpenFake), 71.3% -> 71.3% (MLLM) while real photos called AI-generated stay
        # 2.6% -> 2.8% and 1.6% -> 1.6% (worst-source limit 3%). Typical case: an AI editor that redrew the whole photo.
        res.notes.append(f"AI traces spread across the picture: {tiles.raw_features['shaded']} of 9 detector-map tiles are above the "
                         "tile threshold, although the whole-image average is not. This is typical of a photo that an AI tool redrew "
                         "as a whole (for example a Gemini or ChatGPT edit), so the finding is AI-generated.")
        res.fused, res.verdict, res.confidence, res.detail, res.escalate = max(res.fused or 0.0, 0.6), "synthetic", 0.5, "ai_generated", True
    wm = next((v for v in verdicts if v.tool_name == "image_watermark" and not v.error and v.raw_features.get("found")), None)
    if wm is not None and res.detail != "ai_generated":
        # eval/results/watermark_detect_study.json: 0 matches on 2,852 real and 957 other-AI test images.
        res.notes.append("Visible Gemini watermark found (sparkle, bottom-right): direct evidence of the generator, so the finding is "
                         "AI-generated. A visible logo can be added or removed by anyone; it is evidence, not proof.")
        res.fused, res.verdict, res.confidence, res.detail, res.escalate = max(res.fused or 0.0, 0.9), "synthetic", 0.85, "ai_generated", False
    prov = next((v for v in verdicts if v.tool_name == "image_provenance" and not v.error and v.score >= 0.95), None)
    if prov is not None:
        res.notes.append("Provenance rule: embedded Content Credentials declare AI generation; this overrides the detectors.")
        if prov.raw_features.get("hash_mismatch"):     # broken signature: the declaration cannot be trusted on its own
            res.notes.append("Content Credentials declare AI, but the file no longer matches its signed hash: not relied on.")
            res.verdict, res.confidence, res.detail, res.escalate = "uncertain", 0.0, "inconclusive", True
        else:
            res.fused, res.verdict, res.confidence, res.detail = max(res.fused, 0.97), "synthetic", 0.9, "declared_ai"
            res.escalate = False
    return res


def fuse(verdicts: list[ToolVerdict], modality: str, n_words: int = 0, cfg: Optional[dict] = None,
         retries: int = 0) -> FusionResult:
    cfg = cfg or load_calibration()
    if modality == "image" and cfg.get("image_v2") and any(v.tool_name in V2_TOOLS and "logit_views" in v.raw_features for v in verdicts):
        return fuse_image_v2(verdicts, cfg)
    min_conf = float(cfg["min_tool_confidence"])
    spread_limit = float(cfg["spread_threshold"])
    th = cfg["thresholds"][modality]

    usable = [v for v in verdicts if not v.error and v.confidence >= min_conf]
    notes: list[str] = []
    skipped = [v.tool_name for v in verdicts if v not in usable]
    if skipped:
        notes.append(f"Excluded from fusion (error or low confidence): {', '.join(skipped)}.")

    if not usable:
        notes.append("No usable tool verdicts.")
        return FusionResult(None, 0.0, [], {}, "uncertain", 0.0, True, False, notes)

    weights = {
        v.tool_name: cfg["weights"].get(v.tool_name, 1.0) * length_factor(v.tool_name, n_words) * max(v.confidence, 1e-6)
        for v in usable
    }
    total = sum(weights.values())
    fused = sum(weights[v.tool_name] * v.score for v in usable) / total
    stack = (cfg.get("stack") or {}).get(modality)
    if stack:
        # Learned combination of the tools' raw logits (training/calibrate_image_stack.py). Replaces the plain average because the tools are
        # reliable on different image types (face crops vs whole scenes), so a fixed average mixes a good and a useless opinion.
        z = float(stack["bias"])
        for name, coef in stack["coef"].items():
            v = next((u for u in verdicts if u.tool_name == name and not u.error and "raw_logit" in u.raw_features), None)
            if v is not None:
                x = float(v.raw_features["raw_logit"])
                if name in stack.get("positive_only", ()):
                    x = max(x, 0.0)             # only 'traces found' counts as evidence
                z += float(coef) * x + float(stack["present"][name])
        fused = sigmoid(z)
        notes.append("Image score from the learned tool combination (see models/calibration.json 'stack').")
    # Disagreement is judged among tools that carry real weight; advisory (low-weight) tools are only mentioned.
    min_w = float(cfg.get("spread_min_weight", 0.0))
    voters = [v for v in usable if cfg["weights"].get(v.tool_name, 1.0) >= min_w]
    advisory = [v for v in usable if v not in voters]
    scores = [v.score for v in voters]
    spread = (max(scores) - min(scores)) if len(scores) > 1 else 0.0
    if stack:
        spread = 0.0                       # the stack already weighs the tools; raw disagreement alone is not escalated
    for v in advisory:
        if abs(v.score - fused) > spread_limit:
            notes.append(f"Advisory tool {v.tool_name} (low weight) disagrees: {v.score:.2f} vs fused {fused:.2f}.")

    if fused >= th["t_hi"]:
        verdict = "synthetic"
    elif fused <= th["t_lo"]:
        verdict = "authentic"
    else:
        verdict = "uncertain"

    short_text = modality == "text" and 0 < n_words < SHORT_TEXT_WORDS
    if short_text and verdict != "uncertain":
        # Stress test: under ~60 words the classifier is near chance (AUC 0.55 at 25 words) and flags most human texts.
        verdict = "uncertain"
        notes.append(f"Text has only {n_words} words (< {SHORT_TEXT_WORDS}); too short for a reliable verdict, score is indicative only.")

    confidence = abs(fused - 0.5) * 2.0
    if short_text:
        confidence = min(confidence, 0.3)
    disagreement = spread > spread_limit
    if disagreement:
        confidence -= 0.15
        notes.append(
            f"High inter-tool disagreement (spread={spread:.2f}): "
            + ", ".join(f"{v.tool_name}={v.score:.2f}" for v in voters) + "."
        )
    confidence = max(0.0, min(0.95, confidence))

    if len(usable) < 2:
        notes.append("Fewer than two usable tools; verdict rests on a single detector.")
    elif len(voters) < 2:
        notes.append("Only one weighted tool; the others are advisory.")
    if verdict == "uncertain":
        notes.append("Fused score lies inside the uncertain band.")

    escalate = len(usable) < 2 or verdict == "uncertain" or disagreement
    needs_reflexion = len(usable) >= 2 and disagreement and retries == 0
    prov = next((v for v in usable if v.tool_name == "image_provenance" and v.score >= 0.95), None)
    if prov is not None:
        # Provenance beats statistics: the file itself says it was AI-generated. Detectors that disagree are noted, not averaged in.
        others = [f"{v.tool_name}={v.score:.2f}" for v in usable if v is not prov]
        notes.append("Provenance rule: embedded Content Credentials declare AI generation; this overrides the detector average"
                     + (f" (detectors: {', '.join(others)})." if others else "."))
        fused, verdict, confidence = max(fused, 0.97), "synthetic", 0.9
        escalate, needs_reflexion = bool(prov.raw_features.get("hash_mismatch")), False
    return FusionResult(fused, spread, [v.tool_name for v in usable], weights, verdict, confidence,
                        escalate, needs_reflexion, notes)
