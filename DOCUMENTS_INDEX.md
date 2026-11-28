# Documents index

Which documents describe the final system (release tag `final-v2`, 27 Nov 2026), which are history, and which result file backs each headline number.

## 1. Current: describe the final system

| Document | What it is | Read it for |
|---|---|---|
| `Final_Report_Agentic_RAG_Digital_Forensics.docx` | Final report, 24 pages, built by `docs/build_final_report.py` from the result files | The complete account: design, results, limitations |
| `Final_Presentation_Agentic_RAG_Digital_Forensics.pptx` | Final slides, 20 slides, speaker notes from `docs/slide_notes.py` | The presentation |
| `Final_Presentation_Script_and_QA.docx` | Speaking script, demo order, numbers to remember, question bank, built by `docs/build_script_qa.py` | Preparing the presentation |
| [README.md](README.md) | What the system is and how to install and run it | Setup |
| [PROJECT_AUDIT_26NOV.md](PROJECT_AUDIT_26NOV.md) | Pipeline mindmap, weak spots L1-L14 and their status | A five-minute status |
| [PROJECT_LOG.md](PROJECT_LOG.md) | Every step since 21 Nov: prompts, work done, every number, rejected experiments | Full detail and proof of work |
| `MODEL_MANIFEST.sha256` | SHA-256 of every model file the final system loads | Checking a copy of the models matches the release |

## 2. History: correct for their date, not the final state

| Document | Date | Note |
|---|---|---|
| [FAILURE_ANALYSIS_AND_RECOVERY_PLAN.md](FAILURE_ANALYSIS_AND_RECOVERY_PLAN.md) | 21 Nov | Why the mid-semester demo failed, and the recovery plan |
| `Project_Recovery_Report.docx` | 22 Nov | Status part-way through the recovery |
| `Mid_Semester_Report_*.docx/.pdf`, `Mid_Semester_Presentation_*` | 5 Oct | The system that failed; use only for "before vs after" |
| `Agentic_RAG_Digital_Forensics_Synopsis_Report.docx` | Oct | The original proposal |

## 3. Superseded: do not use to describe the system

Everything in `docs/legacy/` (moved there on 27 Nov 2026, each file marked SUPERSEDED). It describes the face-swap / Grad-CAM / EfficientNet system:
ARCHITECTURE, ARCHITECTURE_v1_original_plan, DECISIONS, DEMO_CHECKLIST, FINAL_PROJECT_REPORT, HOW_IT_WORKS, MODELS, PROGRESS_REPORT, RESULTS_AND_PRESENTATION, STRESS_TEST_FINDINGS, TRAINING_GUIDE, WORKLOG, and the mid-semester script and Q&A.

`ForensicsAgent_Portable/` (not in git) was rebuilt on 28 Nov with the final system (guide: `SHOWCASE_GUIDE.docx` inside it). `ForensicsAgent_Portable_OLD_5Oct/` is the old system: do not demo from it.

## 4. Where each headline number comes from

| Claim | Value | Result file |
|---|---|---|
| Small AI edits flagged (any AI label) | 95.9% - 98.0% | `eval/results/system_test_summary_ft2d.csv` |
| ... of which labelled AI-edited (vs AI-generated) | SD faces 59.3% (38.7%); unseen editor 64.9% (30.9%) | same |
| Fully AI images flagged | 65.3% - 73.3% (95% intervals 57.4% - 79.8%) | same; intervals in report Table 5.5a |
| Fully AI images reported "no AI traces" | 10.7% - 14.0% (95% intervals 6.7% - 20.5%) | same |
| Real photos called AI-generated / any AI label | at most 2.7% / at most 5.3% | same |
| Real photos Inconclusive | up to 22.0% | same |
| Team Gemini image, 6 versions | 6 of 6 identified as AI | `eval/results/gemini_variants_final.json` |
| Edit map pixel F1, unseen editor | 0.74 (published) -> 0.88 (ours) | `eval/results/trufor_bench.csv` |
| Detector-map deletion test | gap 0.27, 95% CI [0.17, 0.40] | `eval/results/tile_faithfulness.json` |
| Website screenshots, newest generators | 67% -> 57% flagged (validation) | `eval/results/degradation_study.csv` |
| Same-picture fingerprint | 100% of re-shared / half-size / screenshot copies found, 3% of crops, 0.03% false matches | `eval/results/phash_study.json` |
| Content Credentials declare AI | GPT Image 2 91/100, Nano Banana 2 97/100, FLUX.2 0, Qwen 0, real 0 | `eval/results/c2pa_study.json` |
| Gemini sparkle finder | 0 of 2,852 real test photos matched | `eval/results/watermark_detect_study.json` |
| Text AUROC, five held-out sets | 0.957 - 0.998 | `eval/results/text_final/` |

## 4b. Changes on 28 Nov (after the test numbers above were measured)

- Detector-map rule: Inconclusive + at least 3 of 9 tiles above the tile threshold -> AI-generated. Validation only
  (`eval/results/tile_rule_check.csv`): AI caught 86.8% -> 89.6% (OpenFake), 71.3% -> 71.3% (MLLM) with 4 tiles; real photos called
  AI-generated 2.6% -> 2.8% and 1.6% -> 1.6% (with 3 tiles, now used: 2.9% and 1.6%). Re-run on the TEST sets (`eval/results/tile_rule_test_comparison.csv`):
  18 more AI images flagged, 0 more real photos (threshold 3 tiles, run ft2d = ft2c rows with the 3-tile rule applied); the numbers in section 4 include it.
- Indicative edit map (below threshold) for Inconclusive images, and "Compare with the original". Display only; they
  never change a verdict. The comparison was checked on the team's own photos, not on a dataset.

## 5. Not measured (say so if asked)

Language-model judges and Reflexion; whether RAG improves decisions; phone AI-mode photos; Photoshop or commercial-tool edits; a team-made locked test set; Docker build and CI on the final code; non-native English text.
