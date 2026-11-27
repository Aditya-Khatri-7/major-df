# Why the project failed, and what to do before the deadline (21 Nov 2026)

Sources: all six earlier Claude sessions in this folder (1 Oct to 15 Nov), `WORKLOG.md`, `STRESS_TEST_FINDINGS.md` (rounds 1-8),
the code in `agents/`, `models/calibration.json`, the datasets in `data/processed/`, the submitted documents in
`major project docs submitted/`, and one new test run today on your own `Gemini_Generated_Image_d1j2otd1j2otd1j2.png`.

---

## 1. One-paragraph synopsis (say this to the team)

We built a detector for **2019-2020 face-swap videos** (FaceForensics++, Celeb-DF, WildDeepfake) and then demoed it on
**2025-26 AI images and AI edits** (Gemini, ChatGPT, Bing). Those are different problems. The face models are blind to the new images, and
the fusion step trusts the face models most. The result: wrong verdicts, verdicts that change when the same picture is resized or
forwarded, a heatmap that only explains a model that is already wrong, and benchmark numbers (0.98-0.999) that came from test sets
cut from the same datasets we trained on. The software around the models (API, UI, reports, audit store) is fine. The detectors and the way
we evaluated them are the problem. Fix: change the detectors to ones built for modern generators and for edit localisation, test only on
images the team makes itself, and report the real numbers.

---

## 2. Proof from today's test (your own Gemini image)

The same AI image in six forms, through the shipped pipeline (judge off, as in the demo when the Gemini quota is empty):

| Version of the same image | Face CNN | CLIP probe | Modern detector | Edit localiser | Fused | Verdict |
|---|---|---|---|---|---|---|
| Original PNG | 0.10 | 0.20 | 0.64 | 0.00 | 0.42 | uncertain |
| Metadata stripped | 0.10 | 0.20 | 0.64 | 0.00 | 0.42 | uncertain |
| WhatsApp-like (1600 px, JPEG 75) | 0.11 | 0.17 | **0.37** | 0.00 | **0.09** | uncertain, close to "authentic" (cut-off 0.065) |
| Resized 800 px | 0.20 | 0.13 | 0.48 | 0.00 | 0.26 | uncertain |
| Cropped | 0.10 | 0.17 | 0.69 | 0.00 | **0.50** | uncertain |
| Screenshot-size PNG | 0.11 | 0.17 | 0.65 | 0.00 | 0.44 | uncertain |

What this shows:
- **The two face tools say "real" (0.10-0.20) every time.** They have never seen a modern generator.
- **Only the modern detector notices the fake**, and its score swings from 0.37 to 0.69 depending on compression and cropping.
- **The fused score swings from 0.09 to 0.50 for one picture.** With the Gemini judge switching on and off with its quota, and C2PA
  credentials disappearing whenever an image is screenshotted or pasted, this is exactly the "sometimes synthetic, sometimes authentic" you saw.
- **The edit localiser scores 0.00.** It only knows Stable Diffusion inpainting on faces.

---

## 3. Root causes, ranked

### 1. Wrong data for the task (the biggest cause)
| What the models learned from | What you tested in the demo |
|---|---|
| FF++ (2019), Celeb-DF (2020), WildDeepfake (2020): face-swap **video frames**, tight face crops, old compression | Gemini, ChatGPT, Bing images (2025-26): **whole images**, high resolution, diffusion generators |
| DeepFakeFace: Stable Diffusion 1.x inpainting on faces | Gemini / GPT-image edits of faces, bodies, clothes, backgrounds |

This is the "weird timeline dataset" you noticed. We mixed 2019 face swaps, 2023 Stable Diffusion edits and 2025 generators, and tried to catch all of them at
once with tools that each knew one era. Downloading more face-swap datasets would not fix this. Being "good" on FF++ says nothing about Gemini.

### 2. The fusion trusts the blind tool most
The learned stack (`models/calibration.json`, fitted on 2,498 mostly-face calibration images) gives weights of
**face CNN 0.74**, CLIP 0.27, modern 0.28 and edit 0.20. On a modern image the face CNN is confidently wrong, so it drags the only correct tool
down. The fusion was fitted on old data, so it learned that the old tool matters most.

### 3. No stability, and an uncertain band that covers almost everything
- Image thresholds: "authentic" below 0.065, "synthetic" above 0.83. Nearly every real-world image falls in between.
- Scores depend on resizing, JPEG quality, crop and whether a face is found. Nothing checks whether the answer is stable.
- The verdict changes when the Gemini judge is available or not (free-tier quota), and when C2PA metadata survives or not.

### 4. Small edits (face, body, clothes, background) were never really covered
- Measured on 5 Nov: AUC 0.50-0.54 for edits covering 2-15% of the image, which is chance level.
- The localiser was trained on 2,400 edits we made ourselves, with one editor (Stable Diffusion inpainting) on faces only.
- Many Gemini and ChatGPT "edits" re-render the whole image, which a whole-image detector can catch. A true local edit (Photoshop
  generative fill, inpainting) needs a localisation model trained for that, which we do not have.

### 5. The heatmap could never be right
- It is a **Grad-CAM of the face CNN**, so it shows where a classifier looked, not where the image was changed. Grad-CAM is not a
  manipulation-localisation method.
- It explains the tool that is wrong on modern images.
- It comes from a 12x12 feature map stretched to the image, so it is blurry by construction.
- It is **min-max normalised** (`gradcam.py`), so there is always a bright red blob, **even on a real photo**.
- It is drawn on the face crop, not the whole image.

### 6. The numbers looked "bloated" (the mentor's point was valid)
- The 0.976-0.999 AUROC test sets are other slices of the same datasets we trained on (split by video, but same source, era and
  compression). They are in-distribution scores, not real-world scores.
- The same test sets were reused across 8 rounds of "fix, then re-test". This is adaptive overfitting to the test set.
- The real out-of-distribution numbers were always weak: unseen face-swap methods 0.79, small edits about 0.5, Flux.2 caught 8%.
- The scripts written for the presentation (for example `Listed directory app.pdf`) made claims the system cannot support, such as "Grad-CAM
  highlights the exact boundary blending" and "immediately catches it with confidence >95%".

### 7. Too much scope, too many unproven claims
Text plus image, RAG, LLM judges, Reflexion, case memory and an evidence store all went into one project. The judges never ran reliably
(quota), Binoculars adds nothing (AUC 0.5-0.65), and RAG only adds citations. A faculty member who sees the image verdict fail will
discount the "agentic" layer too.

### 8. Process failure (Claude's part)
Before the 6 Oct presentation, I (Claude) tested on held-out splits of our own datasets and never on fresh images from Gemini or a phone.
On 6 Oct an audit was proposed (leakage scan, shortcut baselines, cross-dataset matrix, external set) and never run. The plan below
makes that external test set the centre of everything.

---

## 4. Direct answers to your questions

| Question | Answer |
|---|---|
| Are we training on the wrong dataset? | **Yes, for images.** Face-swap video datasets cannot teach detection of modern AI images or edits. |
| Were the models not good enough? | The recipe (EfficientNet-B4 on face crops, CLIP linear probe) is a 2020-era face-swap detector. It is fine on that task and blind on the task you demoed. |
| Is the architecture wrong? | The skeleton (API, UI, fusion, report, audit store) is fine. The **tool line-up and the fusion** are wrong for the target, and the heatmap is the wrong method. |
| Was it data leakage? | Not identical files (splits were by video). It was **in-distribution testing plus test-set reuse**, which looks like leakage from outside. |
| Can we catch every small AI change? | Nobody can, including published state-of-the-art work. Whole-image AI generation and large edits are realistic. Tiny edits (a few % of the image) must be stated as a limitation, with numbers. |

---

## 5. New image design (small, honest, demo-able)

```
upload -> normalise (EXIF rotate, SHA-256; same file gives the same cached answer)
   1. Provenance        C2PA / metadata (keep: it is the strongest evidence when present)
   2. "Is it AI-made?"  modern whole-image detector(s), scored on 4 views
                        (original, JPEG 75, downscaled, centre crop) -> median score + spread
   3. "Where was it edited?"  TruFor localiser (pixel map + integrity score + reliability map)
                        -> THIS replaces Grad-CAM as the heatmap
   4. Decision (simple rules, thresholds fitted on half of the team's own test set):
        provenance says AI                 -> AI-generated (cite the credential)
        detector median high, spread low   -> AI-generated
        localiser region high              -> AI-edited, region shown
        all low, spread low                -> "No AI traces found" (never "Authentic")
        spread high or tools disagree      -> Inconclusive, refer to a person
   Legacy face-swap CNN + CLIP: shown as an advisory "video face-swap check", zero weight in the verdict.
```

Heatmap rules:
- Fixed 0-1 colour scale with no min-max normalisation, so a real photo shows an empty map.
- Shown only for regions above 0.5.
- Drawn on the full image, with the reliability map greyed out where TruFor says it cannot judge.

Candidate detectors (check weights and licence on day 1; all are research or non-commercial, which is fine for a college project):
- **TruFor** (CVPR 2023, grip-unina): localisation map, image score and reliability map; weights come from its Docker build script.
  Limitation stated in its paper: it does **not** detect fully generated images, so it complements the whole-image detector.
- **B-Free** (CVPR 2025, grip-unina): trained with local inpainting and social-media degradations. The code and data are public; the weights
  are not confirmed yet.
- **Community Forensics** (CVPR 2025): trained on about 4,800 generators. The dataset is on Hugging Face; the weights are not confirmed yet.
- Fallback if neither has weights: the current SwinV2 (`models/modern_detector`) plus the OpenFake fine-tune (`models/modern_detector_v2`).

Text side: no changes. Present it as the secondary module, with the honest numbers from `STRESS_TEST_FINDINGS.md`.

---

## 6. Datasets: what we have vs what we need

| Have | Keep? |
|---|---|
| FF++, Celeb-DF, WildDeepfake, DeepFakeFace (face swaps, about 13 GB processed) | Only for the advisory face-swap check. **Do not** use them to judge modern images. |
| OpenFake tiny (3,750) + OpenFake train (15k), modern generators | Yes: calibration and a public benchmark. |
| local_edits (7.2k, SD inpainting of faces) | A secondary test only. |
| Text: HC3, MAGE, RAID, hard human text | Unchanged. |

**Needed: the team's own real-world test set (most important, and test-only: never train on it).** With 4 people this takes about 1 day:

| Per person | Count |
|---|---|
| Own phone photos (people, rooms, streets, objects) | 25 |
| AI edits of those same photos (Gemini, ChatGPT, Meta AI, Grok): face change, body, clothes, background, add/remove object | 25 (5 of each type) |
| Fully AI-generated images (several apps, include photoreal people) | 15 |
| WhatsApp-forwarded copy of every image above | doubles the set |

Total: about 260 originals, plus 260 forwarded copies. Record `file, label, tool, edit_type, rough region` in a CSV. Split it once: half to
fit thresholds, half locked for the final numbers. Faculty cannot call this leakage: it was made after the models were chosen, by you, with
current tools.

---

## 7. Day-by-day plan (5 days; squeeze days 3-4 if you have fewer)

| Day | Team (4 people) | Engineering (Claude + 1 person) |
|---|---|---|
| 1 | Build the real-world test set (section 6) and the CSV | Get TruFor running, check B-Free / Community Forensics weights, score every candidate on OpenFake test |
| 2 | Finish the forwarded copies; spot-check the labels | Score all candidates on the calibration half of the team set; choose tools **by those numbers only** |
| 3 | Write the new results section draft | Rewire the image agent to section 5's design: multi-view scoring, TruFor heatmap, new verdict words, legacy tools advisory |
| 4 | Rehearse with fresh images | Run once on the locked half; produce the tables (per edit type, per app, original vs forwarded, false alarms on real photos); update the report and slides |
| 5 | Dry run on the ASUS laptop with images made that morning | Fix only blocking bugs. No retraining. |

Training: **none planned.** With days left, a big retrain is the riskiest move (round 8 showed fine-tuning gives +0.01 AUC). Use strong
pretrained detectors, calibrate thresholds on your own data, and spend the time on honest evaluation and a stable demo.

---

## 8. What to show and say to faculty

1. **Open with the failure analysis** (sections 2-3). Showing that you know exactly why it failed earns more credit than hiding it.
2. **Old vs new on the same locked team test set:** the face-swap stack against the modern stack. Real numbers, even if they are 0.8 and not 0.99.
3. **Live demo with images made in front of them**, including the WhatsApp-forwarded version. The new stability check should give the
   same answer or "Inconclusive", never a flip.
4. **Heatmap only on edited images**, with a blank map on real ones.
5. **Limitations slide with numbers:** tiny edits, unseen generators, text on short inputs.

Never claim "authentic". Say "no AI traces found by these tools".
