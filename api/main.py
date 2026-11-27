"""FastAPI layer: validation, job bookkeeping and HTTP mapping only. No detection logic lives here."""
from __future__ import annotations

import logging
import re
import threading
import uuid
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from agents.common import log
from agents.schemas import initial_state
from api.schemas import (AnalyzeResponse, CorrectionRequest, CorrectionResponse, EvidenceOut, TextRequest,
                         ToolVerdictOut)
from api.security import purge_old_jobs, rate_limit, require_api_key
from api.validation import InputRejected, validate_image_bytes, validate_text
from config import settings
from observability import log_event



def _warm_up_image_models() -> None:
    """Load every image model once on a small blank image so the first real request does not wait for loading.
    Runs in a background thread; a failure only means the first request is slower."""
    try:
        from PIL import Image

        from agents.calibration import load_calibration
        from agents.image_agent import thirdparty, v2
        cfg = load_calibration().get("image_v2")
        if not cfg:
            return
        img = Image.new("RGB", (640, 480), (128, 128, 128))
        v2.score_views(img)
        thirdparty.trufor(img)
        log_event(log, "image_models_warm")
    except Exception as exc:
        log_event(log, "image_warmup_failed", level=logging.WARNING, error=f"{type(exc).__name__}: {exc}")
    # Local text models too (demo check: the first text request took 15.5 s while they loaded, later ones 2.4 s).
    # The LLM judge is a remote API call, so it is not warmed (no request is sent without a user input).
    try:
        from agents.text_agent.tools import dl_classifier, slm_binoculars
        # At least 50 words: Binoculars returns early (without loading its models) below MIN_WORDS = 50, which left
        # the first real text 7 s slower (demo check, 26 Nov).
        sample = " ".join(["This warm-up paragraph exists only to load the local text models before the first real request, "
                           "so that the examiner does not wait while weights are moved to the graphics card."] * 4)
        for key, fn in (("dl", dl_classifier.score_text), ("slm", slm_binoculars.score_text)):
            if key in settings.text_tools:
                fn(sample)
        log_event(log, "text_models_warm")
    except Exception as exc:
        log_event(log, "text_warmup_failed", level=logging.WARNING, error=f"{type(exc).__name__}: {exc}")


def _warm_up_in_slot():
    """Warm up while holding the pipeline slot. Loading TruFor briefly swaps the importable `config` module for TruFor's
    own config.py (agents/image_agent/thirdparty._isolated); a request running at the same moment then failed with
    "cannot import name 'settings' from 'config'" (seen 28 Nov on the first image after start). Holding the slot makes
    the first request wait for the warm-up instead."""
    with _pipeline_slot:
        _warm_up_image_models()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Start-up housekeeping. Never blocks the API from starting."""
    try:
        purge_old_jobs()
    except Exception as exc:
        log_event(log, "startup_purge_failed", level=logging.WARNING, error=str(exc))
    if settings.warmup_models and settings.image_pipeline == "v2":
        import threading
        threading.Thread(target=_warm_up_in_slot, name="warmup", daemon=True).start()
    try:
        from rag.ingest import ensure_knowledge_base
        log_event(log, "knowledge_base_ready", chunks=ensure_knowledge_base())
    except Exception as exc:
        log_event(log, "knowledge_base_unavailable", level=logging.WARNING, error=f"{type(exc).__name__}: {exc}")
    yield


app = FastAPI(title="Forensics Agent API", version="2.1", lifespan=lifespan)
PROTECTED = [Depends(require_api_key), Depends(rate_limit)]

_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_pipeline_slot = threading.Semaphore(1)        # one job at a time: models share a single small GPU


def get_graph():
    from agents.orchestrator import get_graph as build

    return build()


def _job_id_or_404(job_id: str) -> str:
    if not _UUID.match(job_id):
        raise HTTPException(404, "Unknown job.")
    return job_id


def _run(state: dict) -> dict:
    if not _pipeline_slot.acquire(timeout=settings.queue_timeout_s):
        raise HTTPException(503, "The analysis queue is busy. Retry shortly.")
    try:
        return get_graph().invoke(state)
    except Exception as exc:
        log_event(log, "pipeline_failed", level=logging.ERROR, job_id=state["job_id"], error=str(exc))
        raise HTTPException(500, "Analysis failed. See server logs for the job id.") from exc
    finally:
        _pipeline_slot.release()


def _to_response(result: dict) -> AnalyzeResponse:
    report = result.get("report") or {}
    gradcam_url = None
    for v in report.get("tool_verdicts", []):
        if v.get("features", {}).get("gradcam_file"):
            gradcam_url = f"/jobs/{result['job_id']}/gradcam"
    return AnalyzeResponse(
        job_id=result["job_id"],
        modality=result["modality"],
        verdict=result.get("final_verdict"),
        verdict_detail=result.get("verdict_detail"),
        confidence=result.get("final_confidence"),
        fused_score=result.get("fused_score"),
        escalate_to_human=result.get("escalate_to_human", False),
        reflexion_used=report.get("reflexion_used", False),
        verifier_notes=result.get("verifier_notes"),
        tool_verdicts=[
            ToolVerdictOut(tool=v["tool"], score=v["score"], confidence=v["confidence"],
                           explanation=v["explanation"], error=v.get("error", False), features=v.get("features", {}))
            for v in report.get("tool_verdicts", [])
        ],
        evidence=[EvidenceOut(**e) for e in report.get("evidence", [])],
        citations=report.get("citations", []),
        summary=report.get("summary"),
        gradcam_url=gradcam_url,
        findings=(report.get("forensics") or {}).get("findings") or [],
        regions=(report.get("forensics") or {}).get("regions") or [],
        evidence_map_url=(f"/jobs/{result['job_id']}/evidence-map" if (report.get("forensics") or {}).get("evidence_map_file") else None),
        hint_map_url=(f"/jobs/{result['job_id']}/hint-map" if (report.get("forensics") or {}).get("hint_map_file") else None),
        detector_map_url=(f"/jobs/{result['job_id']}/detector-map"
                          if ((report.get("forensics") or {}).get("maps") or {}).get("detectors", {}).get("shaded", 0) > 0 else None),
    )


@app.post("/analyze/text", response_model=AnalyzeResponse, dependencies=PROTECTED)
def analyze_text(req: TextRequest):
    try:
        text = validate_text(req.text)
    except InputRejected as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    state = initial_state(str(uuid.uuid4()), "text", text)
    return _to_response(_run(state))


@app.post("/analyze/image", response_model=AnalyzeResponse, dependencies=PROTECTED)
def analyze_image(file: UploadFile = File(...)):
    limit = settings.max_image_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    try:
        extension = validate_image_bytes(data)
    except InputRejected as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    job_id = str(uuid.uuid4())
    job_dir = Path(settings.jobs_dir) / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / f"input{extension}"
    path.write_bytes(data)
    return _to_response(_run(initial_state(job_id, "image", str(path))))


@app.get("/jobs/{job_id}", dependencies=PROTECTED)
def get_job(job_id: str):
    from evidence_store.models import get_record

    record = get_record(_job_id_or_404(job_id))
    if record is None:
        raise HTTPException(404, "Unknown job.")
    return record


@app.get("/jobs/{job_id}/gradcam", dependencies=PROTECTED)
def get_gradcam(job_id: str):
    path = Path(settings.jobs_dir) / _job_id_or_404(job_id) / "gradcam.png"
    if not path.is_file():
        raise HTTPException(404, "No Grad-CAM image for this job.")
    return FileResponse(path, media_type="image/png")


@app.get("/jobs/{job_id}/evidence-map", dependencies=PROTECTED)
def get_evidence_map(job_id: str):
    path = Path(settings.jobs_dir) / _job_id_or_404(job_id) / "evidence_map.png"
    if not path.is_file():
        raise HTTPException(404, "No evidence map for this job.")
    return FileResponse(path, media_type="image/png")


@app.get("/jobs/{job_id}/hint-map", dependencies=PROTECTED)
def get_hint_map(job_id: str):
    path = Path(settings.jobs_dir) / _job_id_or_404(job_id) / "hint_map.png"
    if not path.is_file():
        raise HTTPException(404, "No indicative edit map for this job.")
    return FileResponse(path, media_type="image/png")


@app.get("/jobs/{job_id}/detector-map", dependencies=PROTECTED)
def get_detector_map(job_id: str):
    path = Path(settings.jobs_dir) / _job_id_or_404(job_id) / "detector_map.png"
    if not path.exists():
        raise HTTPException(404, "No detector map for this job.")
    return FileResponse(path, media_type="image/png")


@app.post("/jobs/{job_id}/compare", dependencies=PROTECTED)
def compare_with_original(job_id: str, file: UploadFile = File(...)):
    """Compare the job's image with an original the examiner supplies; returns where they differ."""
    from agents.image_agent.compare import compare_images

    job_dir = Path(settings.jobs_dir) / _job_id_or_404(job_id)
    inputs = sorted(job_dir.glob("input.*"))
    if not inputs:
        raise HTTPException(404, "No image for this job.")
    data = file.file.read(settings.max_image_mb * 1024 * 1024 + 1)
    try:
        extension = validate_image_bytes(data)
    except InputRejected as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    ref = job_dir / f"reference{extension}"
    ref.write_bytes(data)
    try:
        res = compare_images(inputs[0], ref, job_dir / "compare_map.png")
    except Exception as exc:
        log_event(log, "compare_failed", level=logging.WARNING, job_id=job_id, error=str(exc))
        raise HTTPException(422, "The two images could not be compared.") from exc
    return {**res, "map_url": f"/jobs/{job_id}/compare-map"}


@app.get("/jobs/{job_id}/compare-map", dependencies=PROTECTED)
def get_compare_map(job_id: str):
    path = Path(settings.jobs_dir) / _job_id_or_404(job_id) / "compare_map.png"
    if not path.is_file():
        raise HTTPException(404, "No comparison for this job.")
    return FileResponse(path, media_type="image/png")


@app.post("/jobs/{job_id}/correction", response_model=CorrectionResponse, dependencies=PROTECTED)
def correct_job(job_id: str, body: CorrectionRequest):
    from evidence_store.models import set_correction
    from rag.case_memory import apply_correction

    _job_id_or_404(job_id)
    if not set_correction(job_id, body.label):
        raise HTTPException(404, "Unknown job.")
    try:
        updated = apply_correction(job_id, body.label)
    except Exception as exc:
        log_event(log, "case_memory_update_failed", level=logging.WARNING, job_id=job_id, error=str(exc))
        updated = False
    return CorrectionResponse(job_id=job_id, label=body.label, case_memory_updated=updated)


WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/ui/")


@app.get("/health")
def health():
    from agents.calibration import load_calibration

    import math
    cal = load_calibration()
    bands = cal["thresholds"]
    th = {m: {"lo": bands[m]["t_lo"], "hi": bands[m]["t_hi"]} for m in bands}
    v2 = cal.get("image_v2")
    if v2 and settings.image_pipeline == "v2":          # v2 reading: 0.5 = AI threshold, lo = the "no AI traces" threshold
        th["image"] = {"lo": 1.0 / (1.0 + math.exp(-1.5 * (v2["t_ok"] - v2["t_ai"]))), "hi": 0.5}
    return {
        "thresholds": th,
        "image_pipeline": settings.image_pipeline,
        "status": "ok",
        "llm_configured": settings.llm_configured,
        "text_dl_model": Path(settings.text_dl_model_path, "config.json").exists(),
        "image_dl_model": Path(settings.image_model_path).exists(),
        "calibration_file": Path(settings.calibration_path).exists(),
    }


if WEB_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=WEB_DIR, html=True), name="ui")
