"""Build Final_Presentation_Script_and_QA.docx: speaking script, numbers to remember and question bank for the final review.

    python docs/build_script_qa.py

Uses the mid-semester script (docs/legacy/Midsem_Presentation_Script_and_QA.docx) only as a style template.
Every number comes from eval/results/* (see the comment next to each) or is also on the final slides.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import docx
import docx.shared

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from docs.slide_notes import NOTES  # noqa: E402

TEMPLATE = ROOT / "docs" / "legacy" / "Midsem_Presentation_Script_and_QA.docx"
OUT = ROOT / "Final_Presentation_Script_and_QA.docx"

SLIDES = [  # (number, title, time)
    (1, "Title", "0:30"), (2, "Content", "0:30"), (3, "Introduction", "1:00"), (4, "Concepts and datasets", "1:00"),
    (5, "Literature review (skippable)", "0:45"), (6, "Inference and gap", "1:00"), (7, "Objectives", "0:45"),
    (8, "Methodology", "0:45"), (9, "Architecture", "1:15"), (10, "Modules and deliverables (skippable)", "0:30"),
    (11, "Image pipeline v2", "1:15"), (12, "What the examiner sees + LIVE DEMO", "3:00"), (13, "Results: text", "1:00"),
    (14, "What failed at mid-semester", "1:15"), (15, "Final system on unseen images", "1:30"),
    (16, "Edit map and detector map", "1:00"), (17, "Detectors and problems caught", "1:00"), (18, "Conclusion", "1:15"),
    (19, "References", "0:15"), (20, "Thank you", "0:15"),
]
TITLE_SAY = ("Good morning. We are presenting the final stage of our project, \"Agentic AI and RAG-Based Framework for "
             "Digital Forensics\", guided by Dr. Anish Kumar Vishwakarma. At mid-semester our image demo failed; today we "
             "show what we changed, the measured results on images the system never saw, and what still does not work.")

BEFORE = [
    "Plug in the charger. On battery the GPU is throttled and every image takes about 2.5 times longer (checked 27 Nov: "
    "the full-size Gemini PNG took 12.2 s on battery).",
    "Port 8765 must be free. On 27 Nov another program (updater\\server.py) was holding it. Close it, or start the app on "
    "another port and use that port everywhere below.",
    "Start the app: python -m uvicorn api.main:app --port 8765, then open http://localhost:8765/ui/ . Models warm up in "
    "the background; wait about a minute.",
    "Run the self-check 10 minutes before presenting: python scripts/demo_check.py . Everything must say PASS. On "
    "27 Nov all 10 demo answers were correct; only the timing and battery checks failed, because the laptop was on battery.",
    "Have open: the slides, the folder demo_samples/v2 (8 images, 2 texts), and the final report as a backup if the "
    "demo fails.",
    "Decide before the review whether to clear test runs from case memory (it holds about 800 stored cases, many from "
    "tests). Otherwise the page may cite earlier test examinations of the same picture.",
    "Suggested split for four people: slides 1-6 first speaker, 7-11 second, 12 (demo) and 13-14 third, 15-20 fourth.",
]

DEMO = [
    "ai_edit_face.png: expect AI-edited, with a box on the edited face. Point at the edit map.",
    "real_photo.jpg: expect \"No AI traces found\". Say: it never says authentic, only that no traces were found.",
    "ai_image_qwen_unseen.jpg: expect AI-generated. Say: Qwen was never used in training.",
    "team_gemini_image.png: expect \"Declared AI\" from its signed Content Credentials (made with ChatGPT and Google "
    "Generative AI). Then team_gemini_whatsapp_copy.jpg: the credentials are stripped, but the visible Gemini sparkle is "
    "found, so it is AI-generated.",
    "text_ai_generated.txt and text_human_written.txt: expect synthetic and authentic.",
    "If they show a photo edited by Gemini or ChatGPT (person added, clothes or body changed) and have the original: run "
    "the edited image, then use 'Compare with the original' below the result and upload the original. It boxes what changed "
    "(on the team's own test it boxed the added girl and the changed body outline). Say: these editors redraw the whole "
    "picture, so without the original the detectors may only say Inconclusive.",
    "If they hand you their own image: run it. If it says Inconclusive or misses, say so plainly: about a third of fully "
    "AI images from the newest tools are not flagged, and that is on our limitations slide.",
]

NUMBERS = [  # (item, value, source)
    ("Small AI edits flagged (incl. unseen editor)", "95.9% - 98.0%", "system_test_summary_ft2d.csv"),
    ("Fully AI images flagged (incl. unseen Qwen)", "65.3% - 73.3%", "system_test_summary_ft2d.csv"),
    ("Fully AI images NOT flagged", "26.7% - 34.7%", "system_test_summary_ft2d.csv"),
    ("Fully AI images wrongly cleared (\"no AI traces\")", "10.7% - 14.0%", "system_test_summary_ft2d.csv"),
    ("Real photos called AI-generated", "at most 2.7%", "system_test_summary_ft2d.csv"),
    ("Real photos given ANY AI label (edited or generated)", "at most 5.3%", "system_test_summary_ft2d.csv"),
    ("Edits labelled AI-edited vs AI-generated", "SD faces 59.3% / 38.7%; unseen editor 64.9% / 30.9%",
     "system_test_summary_ft2d.csv"),
    ("95% margin on a 150-image share", "about 6 - 8 points (e.g. 65.3% = 57.4% - 72.5%)", "Wilson interval"),
    ("Real photos Inconclusive", "up to 22.0%", "system_test_summary_ft2d.csv"),
    ("Team Gemini image, 6 versions", "6 of 6 identified as AI (mid-sem: 0 of 6)", "gemini_variants_final.json"),
    ("Edit map pixel F1, unseen editor (published -> ours)", "0.74 -> 0.88", "trufor_bench.csv"),
    ("Website screenshots, newest generators", "67% -> 57% flagged (validation)", "degradation_study.csv"),
    ("Text AUROC, five held-out sets", "0.957 - 0.998", "text_final"),
    ("Gemini sparkle finder false matches", "0 of 2,852 real test photos", "watermark_detect_study.json"),
    ("Content Credentials declare AI", "GPT Image 2 91/100, Nano Banana 2 97/100, FLUX.2 and Qwen 0/100",
     "c2pa_study.json"),
    ("Automated tests", "118 pass", "pytest, 28 Nov"),
    ("Time per image after warm-up (mains power)", "about 2.3 - 2.7 s", "measured 26 Nov"),
]

QA = [
    ("Why did the mid-semester demo fail?",
     "The image detector was trained on 2019-20 face-swap videos (FaceForensics++, Celeb-DF, WildDeepfake). Its 0.976-0.999 "
     "AUROC was measured correctly, but on the wrong task. Faculty tested 2025-26 AI images and edits, which that model had "
     "never seen. We also found a Grad-CAM map that was normalised to always show red, and test sets reused across fixes."),
    ("What exactly did you change after mid-semester?",
     "We rebuilt the image side. Four whole-image detectors are averaged (two SwinV2, B-Free, Community Forensics). TruFor "
     "draws the edit map. Every image is scored in three versions. Thresholds are fitted on validation data, and the "
     "worst source must pass. Content Credentials and the visible Gemini sparkle are checked. New data: OpenFake, the MLLM "
     "benchmark (GPT Image 2, Nano Banana 2, FLUX.2), DiffSeg30k and SD face edits."),
    ("How do you know these numbers are not bloated like before?",
     "Three things. First, one generator (Qwen Image 2.1) and one editor (HunyuanDiT) were never used in training; Qwen is "
     "72.0% flagged. Second, we tested for shortcuts: one detector scored 0.995 just by telling PNG from JPEG, and after "
     "matching size and format the fair score is 0.87. Third, a real photo and all its AI versions always stay in the "
     "same split. One honest caveat: the four-detector combination was chosen after seeing test results, so the clean "
     "check is a team-made test set, which we have not built yet."),
    ("Your system misses about a third of AI images. Is it useful?",
     "It is useful as evidence, not as a final judge. When it says AI-generated it is rarely wrong on real photos (at most "
     "2.7%). Most misses go to Inconclusive, which refers the case to a person; 10.7-14.0% are wrongly cleared. We show "
     "this on the slides ourselves. No published detector we tested is reliable on brand-new generators either: the "
     "published B-Free scored AUC 0.493 on our fair MLLM set before we fine-tuned it."),
    ("Why not just train more to fix the misses?",
     "We tried three times and measured each. B-Free run 3 (more repainted images) did not beat the current model on "
     "validation. Adding a CLIP detector raised false AI-generated calls on real photos to 4.0%, above our 3% limit. "
     "B-Free run 4 (screenshot damage) caught fewer of the newest AI images after calibration. All three were rejected. "
     "With our data the detectors are at their ceiling; the next step is fresh images from the newest generators."),
    ("What happens with a screenshot or a WhatsApp-forwarded image?",
     "Re-shared copies are part of every test: the OpenFake WhatsApp-style set is 69.3% flagged. Website screenshots are "
     "harder: on validation the newest generators dropped from 67% to 57% flagged. This is a known open problem in the "
     "literature, and we state it as a limitation."),
    ("What is the difference between AI-generated and AI-edited?",
     "AI-generated means the whole picture was made by a model, which the four detectors look for. AI-edited means part of "
     "a real photo was changed, such as a face, clothes or background; TruFor finds and outlines that region."),
    ("Why does it never say authentic?",
     "Absence of evidence is not proof. A detector can miss a new generator, so the strongest clean answer is \"no AI "
     "traces found\"."),
    ("When is the answer Inconclusive?",
     "When the reading sits between the two thresholds; when the three versions of the image disagree; when the image is "
     "too small (shorter side under 200 px) or a very long strip (more than 4:1); or for text that is mostly non-Latin "
     "script, because the text tools were trained on English. These input checks were added after we measured that such "
     "inputs were often confidently wrong."),
    ("How are the thresholds chosen?",
     "On validation data only, never on test data. The rule is that for every data source at most 3% of real photos are "
     "called AI and at most 10% of AI images are cleared. On the unseen test sets 10.7-14.0% were cleared, which shows the "
     "test sets are harder than validation, and we report that."),
    ("Can we trust the maps?",
     "The edit map is measured against true edit masks: pixel F1 0.88 on the unseen editor and 0.95 on SD face edits. The "
     "detector map passed a deletion test: hiding the marked tiles lowers the reading by 0.37, random tiles by 0.09, with "
     "a 95% interval for the gap of 0.17-0.40. It is shown only when at least one tile is marked, and it is labelled "
     "approximate."),
    ("How does it know our Gemini image is AI?",
     "The original file carries signed Content Credentials that record creation by ChatGPT and Google Generative AI. A "
     "WhatsApp copy loses those, but the visible Gemini sparkle survives and our finder detects it (0 false matches on "
     "2,852 real test photos). The half-size and cropped copies are caught by the detectors. A logo can be added or removed "
     "by anyone, and the report says so."),
    ("What does RAG do? Does it change the verdict?",
     "No, retrieval never changes a score. It adds cited notes from the knowledge base (detectors, generators, known "
     "limits) and earlier examinations of the same picture or the same text. Pictures are matched by a perceptual "
     "fingerprint: 100% of re-shared, half-size and screenshot copies were found, and 0.03% of different-image pairs "
     "matched. Crops are not found (3%)."),
    ("What is agentic about it? Isn't it just a pipeline?",
     "The detectors are tools. The agentic part is the LangGraph controller: it routes by input type, collects evidence "
     "from several tools, retrieves supporting knowledge and passes everything to a verifier. The verifier can refuse to "
     "decide and refer the case to a person. For text, when tools disagree and the language-model judge is available, it "
     "re-runs the judge once with the other tools' readings (Reflexion)."),
    ("How often does Reflexion run, and does it help?",
     "Not measured, and we say so. It runs for text only and needs the free-tier Gemini judge to answer. The image "
     "pipeline has no language-model judge, so images never use it."),
    ("Why are the language-model judges not benchmarked?",
     "The free Gemini tier allows too few calls for a proper calibration set. The system is built to work without the "
     "judge: if it does not answer within 10 seconds it is skipped, and the local text tools decide."),
    ("Text results?",
     "Unchanged since mid-semester: AUROC 0.957-0.998 on five held-out sets, including an unseen generator and unseen "
     "attacks. The hardest sets are 58-61% caught at 1% false positives. Input normalisation lifted the homoglyph attack "
     "from 0.72 to 0.99. Very long texts are read in up to 8 windows of 254 tokens, so the end of a very long text is not "
     "examined."),
    ("Your system said Inconclusive on our photo where Gemini added a person. Why can't it show the edit?",
     "Gemini and ChatGPT edits redraw the whole photo while keeping its layout, so there is no pasted patch with a "
     "boundary for the edit map to find, and the whole-image detectors read it as only partly AI-like (on our own test "
     "the reading was about 0.7, under the 1.15 AI threshold, so Inconclusive and referred to a person). The detector "
     "map still shaded the tiles where the added person is. When the original is available, 'Compare with the original' "
     "marks exactly what changed. Without the original, this kind of edit is one of our known weak cases."),
    ("We only changed the hairstyle with Gemini. Why does it say AI-generated and not AI-edited?",
     "Gemini and ChatGPT do not paste a new hairstyle in; they redraw the whole photo. The detector map then finds AI "
     "traces spread across the picture (on our test even the sofa and legs), and the edit map finds no pasted patch. A "
     "rule added on 28 Nov, chosen on validation data and confirmed on the test sets (18 more AI images flagged, 0 more real photos), turns an Inconclusive reading with at least 3 of 9 AI-like "
     "tiles into AI-generated, and the page explains that AI-edited photos can appear under AI-generated."),
    ("Does it detect face-swap deepfake videos?",
     "No. Classic face swaps are not covered by the final image system, and video is future work. We list this as a "
     "limitation."),
    ("What about phone photos with AI beauty or night mode, or Photoshop edits?",
     "Not measured. None of our test sets contain them. It is the first thing a team-made test set should cover."),
    ("Where does it run and how fast?",
     "On one laptop with an RTX 5080 16 GB GPU. About 2.3-2.7 s per image after warm-up on mains power. Models warm up in "
     "the background at start-up."),
    ("Is it secure and is the evidence kept intact?",
     "Files are checked by content, not by name (10 MB and size limits). There is an optional API key and a rate limit, "
     "and job ids are random UUIDs. Every case stores a SHA-256 hash of the input, the readings, the citations and the "
     "model and calibration version. In our 24-input stress test (broken, empty, renamed, huge, tiny files) nothing "
     "crashed."),
    ("Is this admissible as legal evidence?",
     "No. It is a screening and decision-support tool that gives probabilistic evidence, not proof."),
    ("Is it industry-ready?",
     "Not yet. The image detectors need regular retraining on new generators. The Docker build and CI were not re-run on "
     "the final code. It runs on one machine. It is a working, honestly measured research prototype."),
    ("Did you use AI tools to build this?",
     "Answer truthfully and consistently with your acknowledgement page."),
    ("What did each of you contribute?",
     "Prepare this yourselves: one honest sentence each."),
]

NO_BLUFF = [
    "About a third of fully AI images from the newest tools are not flagged, and 10.7-14.0% are wrongly cleared.",
    "The four-detector combination was chosen after seeing test results. The team-made test set does not exist yet.",
    "Reflexion and the language-model judges were never measured.",
    "Phone AI-mode photos, Photoshop or commercial-tool edits, drawings and memes were never tested.",
    "Face-swap video deepfakes are not covered by the final system.",
    "Docker and CI were not re-run on the final code.",
    "If you do not know: \"We have not measured that; here is how we would test it.\"",
]


def _borders(tbl):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        for k, v in (("val", "single"), ("sz", "4"), ("color", "A6A6A6")):
            e.set(qn(f"w:{k}"), v)
        b.append(e)
    tbl._tbl.tblPr.append(b)


def clear_body(doc):
    body = doc.element.body
    for el in list(body):
        if not el.tag.endswith("sectPr"):
            body.remove(el)


def main():
    doc = docx.Document(str(TEMPLATE))
    table_tpl = copy.deepcopy(doc.tables[0]._tbl)
    clear_body(doc)
    doc.add_paragraph("Final Presentation: Script and Question Bank", style="Heading 1")
    doc.add_paragraph("Agentic AI and RAG-Based Framework for Digital Forensics", style="Normal (Web)")
    doc.add_paragraph("How to use this: read the script once or twice and put it in your own words; do not recite it. "
                      "Times add up to about 18 minutes. Every number here is on the slides or in eval/results.", style="note")

    doc.add_paragraph("Part 1. Before you walk in", style="Heading 2")
    for t in BEFORE:
        doc.add_paragraph("• " + t, style="Normal").paragraph_format.space_after = docx.shared.Pt(4)

    doc.add_paragraph("Part 2. Slide-by-slide script", style="Heading 2")
    for n, title, tm in SLIDES:
        doc.add_paragraph(f"Slide {n}: {title} ({tm})", style="Heading 3")
        doc.add_paragraph(TITLE_SAY if n == 1 else NOTES[n], style="say")
        if n == 12:
            doc.add_paragraph("Live demo, in this order (files in demo_samples/v2):", style="note")
            for t in DEMO:
                doc.add_paragraph("• " + t, style="Normal").paragraph_format.space_after = docx.shared.Pt(4)
            doc.add_paragraph("If the demo fails: say so, show the example strip on this slide and the report, and carry on.",
                              style="note")

    doc.add_paragraph("Part 3. Numbers to remember", style="Heading 2")
    tbl = doc.add_table(rows=1, cols=3)
    tbl._tbl.tblPr.getparent().replace(tbl._tbl.tblPr, copy.deepcopy(table_tpl.tblPr))
    _borders(tbl)
    for c, h in zip(tbl.rows[0].cells, ("Item", "Value", "Source")):
        c.text = h
    for row in NUMBERS:
        cells = tbl.add_row().cells
        for c, v in zip(cells, row):
            c.text = v

    doc.add_paragraph("Part 4. Question bank", style="Heading 2")
    for i, (q, a) in enumerate(QA, 1):
        p = doc.add_paragraph(style="Normal (Web)")
        p.add_run(f"{i}. {q}").bold = True
        p.add_run("\n" + a)

    doc.add_paragraph("Part 5. Do not bluff on these", style="Heading 2")
    for t in NO_BLUFF:
        doc.add_paragraph("• " + t, style="Normal").paragraph_format.space_after = docx.shared.Pt(4)
    doc.save(str(OUT))
    print("written", OUT)


if __name__ == "__main__":
    main()
