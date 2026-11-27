# Project audit, 26 Nov 2026

Status of the whole project, mapped on the team's pipeline (input -> orchestrator -> agents -> RAG -> verifier -> output), with every weak spot found in a code-level audit and what is being done about each. Numbers come from result files in `eval/results/` and `models/calibration.json`; nothing here is estimated.

## 1. Mindmap

```mermaid
mindmap
  root((Forensics Agent))
    Input
      API validates file by content
      SHA-256 hash, job record
      Weak: no image-quality check before scoring
    Orchestrator
      LangGraph routes text or image
      One Reflexion re-check when tools disagree
      Weak: if image v2 crashes it silently falls back to the old face-swap tools
    Agents
      Text agent
        DeBERTa-v3 + Binoculars + optional LLM judge
        AUROC 0.957-0.998 on held-out sets
      Image agent v2
        4 detectors averaged, 3 versions per image
          Fully AI images flagged 65-71 percent
          Unseen generator Qwen 71 percent
          Weak: newest tools and screenshots
        TruFor edit map
          Small edits flagged 96-98 percent
          Unseen editor pixel F1 0.88
        Detector map, 3x3 tiles
          Faithful in deletion test
          Shown only when a tile is shaded
        Content Credentials check
    RAG
      ChromaDB literature and fingerprint notes
      Case memory of past examinations
      Weak: notes describe the OLD system
      Weak: image cases matched by text of readings, not by image
      Weak: test runs stored as earlier cases
    Verifier
      Calibrated on validation only, worst source must pass
      Verdicts AI-generated, AI-edited, Inconclusive, No AI traces
      Never says authentic
      Open decision: clear threshold and screenshot rule
    Output
      Web case record, evidence maps, verifier notes
      Final report 21 pages, slides 20
      Weak: report and slides do not yet show the detector map
    Engineering
      92 tests pass
      Weak: nothing committed to git
      Weak: third_party code and weights not reproducible from the repo
      Weak: requirements miss opencv, timm, yacs, c2pa
      Weak: first request takes 15 s while models load
```

## 2. Where the project stands

| Area | Status | Evidence |
|---|---|---|
| Small AI edits (face, clothes, background) | Strong: 96-98% flagged, edit shown on the map | `system_test_summary_ft2b.csv`, `trufor_bench.csv` |
| Fully AI images, known generator families | Fair: 64-71% flagged, 11-14% wrongly cleared | `system_test_summary_ft2b.csv` |
| Fully AI images from the newest tools or as screenshots | Weak: GPT Image 2.6 screenshot cleared; screenshots cost about 10 points on GPT Image 2 / Nano Banana 2 | `degradation_study.csv` |
| Real photos | Good: at most 2.7% called AI-generated, at most 3.3% AI-edited, 18-22% Inconclusive (incl. under-200 px images held back by the input check) | `system_test_summary_ft2b.csv` |
| Stability (same image, different copies) | Fixed by design: disagreement gives Inconclusive | `fusion.py`, tests |
| Text detection | Good, unchanged since mid-semester | mid-semester result files |
| Speed | 2.3-2.7 s per image after warm-up; 15 s for the first request | measured 26 Nov |

## 3. Weak spots (loopholes) found in the audit

| # | Stage | Weak spot | Severity | Action |
|---|---|---|---|---|
| L1 | Agents | Newest generators (GPT Image 2.6, Nano Banana 2.x) and screenshots are often missed | **High** | Needs fresh images from those tools (team task, option A); screenshot rule is a policy choice (option B). Not changed without the team's decision |
| L2 | Orchestrator | If image v2 crashes, the old face-swap tools answer instead, silently | **High** (could produce a wrong verdict in a demo) | Fix: a v2 failure gives an error verdict and Inconclusive, never the old tools |
| L3 | RAG | Knowledge-base notes describe the old system (Grad-CAM, face swaps); nothing on TruFor, B-Free, Community Forensics, GPT Image / Nano Banana, screenshots | Medium | Fix: add notes in our own words with the measured numbers; mark old notes as legacy |
| L4 | RAG | Image cases are matched by the text of detector readings, so "earlier case" citations are mostly unrelated images | Medium | Fix: match image cases by a perceptual hash of the image, so the same picture (or a re-shared copy) is found and its earlier verdict shown; test robustness first |
| L5 | RAG | Test and demo runs are stored in case memory and cited later | Medium | Clearing case memory deletes data, so it is left for the team to decide before the demo |
| L6 | Engineering | `requirements.txt` misses opencv, timm, yacs, c2pa: a fresh install or Docker build fails on the image pipeline | **High** (reproducibility) | Fix: add them with the versions in use |
| L7 | Engineering | `third_party/` (TruFor, B-Free, Community Forensics) is git-ignored and not fetched by any script | **High** (reproducibility) | Fix: setup script with repo URLs, commits, weight URLs and checksums (written, not run) |
| L8 | Engineering | Nothing is committed to git; about 60 changed or new files exist only on this disk | **High** (risk of loss) | Needs the team's go-ahead to commit |
| L9 | Output | First request after start takes 15 s (models load), which looks frozen in a live demo | Medium | Fix: warm the models up in the background at startup |
| L10 | Output | Report and slides do not mention the detector map, the screenshot study or the research behind them | Medium | Fix: add a short section and rebuild both |
| L11 | Tests | New code (detector map, readable view names, summary rule, API route) has no tests | Medium | Fix: add tests |
| L12 | Verifier | "No AI traces" threshold (0.40) clears 3-8% of validation AI images | Policy | Trade-off table in `PROJECT_LOG.md`; the team decides |

## 4. Loop for each fix

Research or inspect -> measure on validation -> fit it into the pipeline stage -> build -> test -> re-measure -> log. A fix that does not improve its measurement is reverted and reported.

## 5. Outcome of the loop (26 Nov)

| # | Weak spot | Status | Evidence |
|---|---|---|---|
| L1 | Newest generators and screenshots missed | **Open, the team decides** (fresh images, or screenshot rule) | screenshot study: 67% -> 57% flagged on GPT2/NB2 |
| L2 | Silent fallback to the old face-swap tools | **Fixed**: failure gives an error verdict, Inconclusive and a referral | test `test_v2_failure_never_falls_back_to_old_face_tools` |
| L3 | Knowledge base described the old system | **Fixed**: 4 new notes, 4 old notes marked legacy | relevant queries retrieve the new notes first |
| L4 | Image cases matched by wording of readings | **Fixed**: picture fingerprint | 100% of re-shared / resized / screenshot copies found, 0.03% false matches; crops not found |
| L5 | Test runs stored in case memory | **Open, the team decides** (clearing deletes data) | 613 stored cases |
| L6 | Missing packages | **Fixed** | `requirements.txt` |
| L7 | third_party not reproducible | **Fixed**: `scripts/setup_third_party.py` | `--verify`: all OK |
| L8 | Nothing committed to git | **Open, needs the team's go-ahead** | about 70 files only on disk |
| L9 | First request 15 s | **Fixed**: background warm-up | first request 3.4 s |
| L10 | Report and slides missing new parts | **Fixed** | report 22 pages (sections 5.5, 5.7, 5.8), slide 16 |
| L11 | New code untested | **Fixed** | 101 tests pass |
| L12 | Clear-threshold policy | **Open, the team decides** | trade-off table in PROJECT_LOG |
| L13 | Every text cited the same two unrelated cases (found during the loop) | **Fixed**: earlier cases only by matching content; verifier says when an answer changed | live check: relevant notes cited; consistency note shown |
| L14 | README described the old system (found during the loop) | **Fixed** | README, `.env.example` |

## Final re-measurement (26 Nov, morning, on mains power)

`eval/system_test.py --n 150 --tag ft2b` with the complete final system (input checks, watermark rule, C2PA chain).
Against ft2: edits unchanged (95.8-98.0% flagged); fully AI 64.0-70.7% flagged (was 64.6-71.4%), 10.7-14.0% cleared;
real photos AI-generated at most 2.7% (unchanged), Inconclusive 18.0-22.0% (was 16.7-20.0%; 13 real images under 200 px
now held back by the input check); team Gemini image 6/6 AI-generated (was 3/6). Report and slides rebuilt from ft2b.
Demo self-check from a cold start: 21/21 pass after text models were added to the start-up warm-up.
