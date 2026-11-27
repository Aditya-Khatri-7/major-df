# Forensics Agent

Agentic AI + RAG system that detects AI-generated **text** and AI-generated or AI-edited **images**, explains its
reasoning, shows where an image was changed, and refers uncertain cases to a human.

```
Web interface -> FastAPI (input checked by content, SHA-256) -> LangGraph orchestrator
   text:  DeBERTa-v3 classifier | Qwen Binoculars (SLM) | LLM judge (Gemini or Claude, optional)
   image (v2, default): 3 versions of the image (original, re-shared copy, 85% crop)
          -> 4 whole-image detectors, mean z-score (SwinV2 v2, SwinV2 v3, B-Free fine-tuned, Community Forensics)
          -> TruFor edit map (fine-tuned) + detector map (3 x 3 tiles) + Content Credentials check
   -> RAG (knowledge-base notes by meaning; earlier cases only for the same picture / same text)
   -> verifier (calibrated rules, stability check, Inconclusive band, referral;
               text only: one Reflexion retry of the LLM judge when the tools disagree. Images never use Reflexion)
   -> report (AI-generated / AI-edited / Inconclusive / No AI traces found; never "authentic") -> audit record
```

Status, results and weak spots: [PROJECT_AUDIT_26NOV.md](PROJECT_AUDIT_26NOV.md), full history: [PROJECT_LOG.md](PROJECT_LOG.md),
final report: `Final_Report_Agentic_RAG_Digital_Forensics.docx`. Which document is current, and which result file backs
each headline number: [DOCUMENTS_INDEX.md](DOCUMENTS_INDEX.md). Mid-semester design documents are kept in `docs/legacy/`
as history only.

## Quick start

```bash
pip install -r requirements.txt            # PyTorch first for your CUDA version, see requirements.txt
python scripts/setup_third_party.py        # TruFor, B-Free, Community Forensics at the exact versions used (checksummed)
cp .env.example .env                       # add GEMINI_API_KEY (or ANTHROPIC_API_KEY); judges are optional
python rag/ingest.py --kb-dir rag/knowledge_base
uvicorn api.main:app --port 8765           # web interface: http://localhost:8765/ui/  (API docs: /docs)
```
Our own fine-tuned weights (`models/detector_ft/bfree/best.pt`, `models/modern_detector_v3`, `models/trufor_ft/final.pth.tar`)
and the calibration (`models/calibration.json`) come from the training scripts; until they exist the corresponding tools
report an error verdict and the case is referred to a person. The image models warm up in the background at start-up
(first request about 3 s instead of 15 s; `WARMUP_MODELS=false` turns this off). `IMAGE_PIPELINE=v1` restores the old
face-swap pipeline for comparison only.

## API

| Endpoint | Purpose |
|---|---|
| `POST /analyze/text` | `{"text": "..."}` (20 to 20,000 words) |
| `POST /analyze/image` | multipart upload; JPEG/PNG/WebP checked by content, max 10 MB |
| `GET /jobs/{id}` | stored audit record and report |
| `GET /jobs/{id}/evidence-map` | edit map (TruFor): regions judged edited inside the photo |
| `GET /jobs/{id}/detector-map` | detector map: tiles the AI-image detectors find most AI-like (only when a tile is shaded) |
| `GET /jobs/{id}/gradcam` | Grad-CAM figure (legacy v1 pipeline only) |
| `POST /jobs/{id}/correction` | `{"label": "authentic"\|"synthetic"}`: human label, feeds case memory |
| `GET /health` | liveness, decision bands and which models are present |

## Docker

```bash
docker compose up --build                                          # CPU; web interface at http://localhost:8000/
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up  # NVIDIA GPU
```
Models are mounted read-only from `./models`; run `scripts/setup_third_party.py` before building so `third_party/` exists.
Secrets come from `.env` at run time (never baked into images).

## Layout

| Folder | Contents |
|---|---|
| `api/` | HTTP layer and input validation only |
| `agents/` | orchestrator, text/image agents and tools, fusion, verifier, Reflexion, report |
| `rag/` | ChromaDB store, ingestion, retriever, case memory, image/text fingerprints, `knowledge_base/` notes |
| `evidence_store/` | SQLAlchemy audit records, hashing |
| `training/` | fine-tuning (detectors, TruFor), calibration (`calibrate_image_v2.py`, `calibrate_tile_map.py`) |
| `eval/` | benchmarks, fair and unseen-generator tests, end-to-end system test, map faithfulness, screenshot study |
| `data/` | dataset preparation (grouped, leakage-safe splits; fair size/format-matched test sets) |
| `scripts/` | `setup_third_party.py` |
| `tests/` | unit and integration tests (no models or API key needed) |

## Tests and lint

```bash
pytest tests -q
ruff check .
```

## Limits (be honest in the report)
Detection is probabilistic. Measured on unseen images: small AI edits are flagged 96-98% of the time, fully AI-generated
images 64-71%, and 11-14% of AI images are wrongly reported as "no AI traces"; the newest generators and website
screenshots are the main weakness. Classic face swaps are not covered by the v2 image detectors. Not in scope: legal
chain-of-custody, load testing, prompt-injection red-teaming beyond the input-as-data hardening.
