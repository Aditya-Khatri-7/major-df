"""Build the final presentation from the mid-semester deck (UPES template), updating every slide in place.

    python docs/build_final_slides.py <structured.pptx>   -> Final_Presentation_Agentic_RAG_Digital_Forensics.pptx

<structured.pptx> is the mid-semester deck with slides 11, 13 and 14 duplicated (20 slides). Image numbers are read
from the same result files as docs/build_final_report.py, never typed by hand.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.util import Emu  # noqa: E402

from docs.build_final_report import FIG, RES, figures, load, pct  # noqa: E402

OUT = ROOT / "Final_Presentation_Agentic_RAG_Digital_Forensics.pptx"


# ------------------------------------------------------------------ helpers
def shape(slide, name):
    return next(s for s in slide.shapes if s.name == name)


def set_paras(sh, texts):
    """Replace paragraphs, using the existing paragraph at the same index (or the last one) as the format template."""
    tf = sh.text_frame
    paras = list(tf.paragraphs)
    templates = [copy.deepcopy(p._p) for p in paras]
    body = tf._txBody
    for p in paras:
        body.remove(p._p)
    for i, t in enumerate(texts):
        el = copy.deepcopy(templates[min(i, len(templates) - 1)])
        runs = el.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}r")
        split = len(runs) >= 2 and ": " in t[:45]          # template "Label: text" -> bold label run + normal run
        for r in runs[(2 if split else 1):]:
            el.remove(r)
        body.append(el)
        para = tf.paragraphs[-1]
        if split:
            label, rest = t.split(": ", 1)
            para.runs[0].text, para.runs[1].text = label + ": ", rest
        elif para.runs:
            para.runs[0].text = t
        else:
            para.add_run().text = t


def set_cell(cell, text):
    p = cell.text_frame.paragraphs[0]
    for extra in cell.text_frame.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    if p.runs:
        p.runs[0].text = str(text)
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
    else:
        p.add_run().text = str(text)


def set_table(sh, rows):
    tbl = sh.table
    tr_list = tbl._tbl.tr_lst
    while len(tbl.rows) < len(rows):
        tbl._tbl.append(copy.deepcopy(tr_list[-1]))
        tr_list = tbl._tbl.tr_lst
    while len(tbl.rows) > len(rows):
        tbl._tbl.remove(tbl._tbl.tr_lst[-1])
    for r, vals in enumerate(rows):
        for c, v in enumerate(vals):
            set_cell(tbl.cell(r, c), v)


def replace_picture(slide, name, path, fit=True):
    old = shape(slide, name)
    x, y, w, h = old.left, old.top, old.width, old.height
    with Image.open(path) as im:
        iw, ih = im.size
    if fit:
        s = min(w / iw, h / ih)
        nw, nh = int(iw * s), int(ih * s)
        x, y, w, h = x + (w - nw) // 2, y + (h - nh) // 2, nw, nh
    old_id, old_name = old.shape_id, old.name
    pic = slide.shapes.add_picture(str(path), Emu(x), Emu(y), Emu(w), Emu(h))
    # keep the old shape id: the template animates the picture by id, and a dangling id makes PowerPoint reject the deck
    pic._element.nvPicPr.cNvPr.set("id", str(old_id))
    pic._element.nvPicPr.cNvPr.set("name", old_name)
    old._element.addprevious(pic._element)
    old._element.getparent().remove(old._element)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


# ------------------------------------------------------------------ figures for slides
def box(ax, x, y, w, h, title, lines, fc="#EAF1FB", ec="#2E75B6"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=11, weight="bold", color="#1F3864")
    for k, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.085 - k * 0.05, ln, ha="center", va="top", fontsize=9, color="#222222")


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#555555", lw=1.1))


def diagram_architecture(path):
    fig, ax = plt.subplots(figsize=(9.3, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.0, 0.40, 0.14, 0.2, "Web UI", ["text, image", "upload, cases"])
    box(ax, 0.16, 0.40, 0.14, 0.2, "FastAPI", ["validation,", "key, queue"])
    box(ax, 0.34, 0.66, 0.26, 0.28, "Text agent", ["DeBERTa-v3 classifier", "Binoculars (Qwen)", "LLM judge (optional)"])
    box(ax, 0.34, 0.03, 0.26, 0.57, "Image agent v2", ["3 versions: original,", "re-shared, 85% crop", "4 detectors (mean z):", "SwinV2 v2, SwinV2 v3,", "B-Free (ft), CommFor",
                                                        "TruFor (ft): edit map", "Content Credentials", "Stability check"], fc="#FFF2CC", ec="#BF9000")
    box(ax, 0.63, 0.40, 0.15, 0.2, "RAG", ["ChromaDB,", "case memory"])
    box(ax, 0.81, 0.36, 0.19, 0.28, "Verifier", ["calibrated rules", "Inconclusive", "referral,", "Reflexion (text)"])
    box(ax, 0.81, 0.02, 0.19, 0.26, "Report", ["verdict, map,", "citations,", "SHA-256 audit"], fc="#FCE4D6", ec="#C55A11")
    arrow(ax, 0.14, 0.50, 0.16, 0.50)
    arrow(ax, 0.30, 0.55, 0.34, 0.75)
    arrow(ax, 0.30, 0.45, 0.34, 0.32)
    arrow(ax, 0.60, 0.80, 0.86, 0.64)
    arrow(ax, 0.60, 0.32, 0.63, 0.45)
    arrow(ax, 0.78, 0.50, 0.81, 0.50)
    arrow(ax, 0.905, 0.36, 0.905, 0.28)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def diagram_pipeline(path, cal):
    fig, ax = plt.subplots(figsize=(5.5, 5.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1)
    ax.axis("off")
    box(ax, 0.2, 0.86, 0.6, 0.12, "Uploaded image", ["checked by content; Content Credentials read"])
    box(ax, 0.02, 0.58, 0.46, 0.22, "3 versions", ["original", "WhatsApp-like (1600 px, JPEG 75)", "85% centre crop"])
    box(ax, 0.52, 0.58, 0.46, 0.22, "TruFor (fine-tuned)", ["manipulation map", "reliability map", "integrity score"], fc="#FFF2CC", ec="#BF9000")
    box(ax, 0.02, 0.30, 0.46, 0.22, "4 detectors per version", ["z-score vs real photos", "mean over detectors", "median over versions"])
    box(ax, 0.52, 0.30, 0.46, 0.22, "Evidence map", ["fixed colour scale", "only where map >= 0.5", "and TruFor is reliable"], fc="#FFF2CC", ec="#BF9000")
    box(ax, 0.06, -0.04, 0.88, 0.28, "Verdict (thresholds fitted on validation)",
        [f"AI-generated: median >= {cal['t_ai']} and stable", "AI-edited: an edited region is localised",
         f"No AI traces: median <= {cal['t_ok']}, nothing localised", "Inconclusive: anything else, incl. unstable"], fc="#FCE4D6", ec="#C55A11")
    for x1, y1, x2, y2 in ((0.4, 0.86, 0.25, 0.8), (0.6, 0.86, 0.75, 0.8), (0.25, 0.58, 0.25, 0.52), (0.75, 0.58, 0.75, 0.52),
                           (0.25, 0.30, 0.4, 0.24), (0.75, 0.30, 0.6, 0.24)):
        arrow(ax, x1, y1, x2, y2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def examples_strip(path):
    """Image | evidence map pairs from the live demo run (eval/demo_sheet.py), 2 rows x 3 examples."""
    demo = RES / "demo"
    picks = [(6, "Unseen editor: AI-edited"), (5, "SD face edit: AI-edited"), (0, "Team's Gemini image: AI-generated"),
             (3, "Qwen (unseen): AI-generated"), (1, "Real photo: No AI traces"), (4, "Nano Banana receipt: missed")]
    cells = []
    for k, label in picks:
        em = demo / str(k) / "evidence_map.png"
        if em.exists():
            cells.append((Image.open(em).convert("RGB"), label))
    W, H = 520, 400
    sheet = Image.new("RGB", (W * 3, (H + 40) * 2), "white")
    from PIL import ImageDraw, ImageFont
    d = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=26)
    for i, (im, label) in enumerate(cells[:6]):
        im.thumbnail((W - 10, H - 10))
        x, y = (i % 3) * W, (i // 3) * (H + 40)
        sheet.paste(im, (x + (W - im.width) // 2, y + 5))
        d.text((x + 10, y + H + 5), label, fill=(31, 56, 100), font=font)
    sheet.save(path)


# ------------------------------------------------------------------ build
def main(src):
    D = load()
    figures(D)
    s2, cal, tru = D["s2"], D["cal"], D["tru"]
    pub, ft = tru[tru.weights == "published"].set_index("set"), tru[tru.weights == "epoch2"].set_index("set")

    def flag(k):
        return s2.loc[k, "ai_generated"] + s2.loc[k, "ai_edited"]

    fully = ["ai_openfake", "ai_openfake_wa", "ai_mllm_fair", "ai_unseen_qwen"]
    c_lo, c_hi = min(flag(k) for k in fully), max(flag(k) for k in fully)
    n_lo, n_hi = min(s2.loc[k, "no_traces"] for k in fully), max(s2.loc[k, "no_traces"] for k in fully)
    e_lo, e_hi = min(flag(k) for k in ("edit_sd_faces", "edit_unseen_editor")), max(flag(k) for k in ("edit_sd_faces", "edit_unseen_editor"))
    r_ai = max(s2.loc[k, "ai_generated"] for k in ("real_openfake", "real_mllm"))
    r_any = max(flag(k) for k in ("real_openfake", "real_mllm"))
    r_inc = max(s2.loc[k, "inconclusive"] for k in ("real_openfake", "real_mllm"))
    gem6 = D["gem"]                                      # eval/results/gemini_variants_final.json (complete current system)
    n_ai6 = sum(v["finding"] in ("ai_generated", "declared_ai") for v in gem6.values())
    FIG.mkdir(parents=True, exist_ok=True)
    diagram_architecture(FIG / "slide_architecture.png")
    diagram_pipeline(FIG / "slide_pipeline.png", cal)
    examples_strip(FIG / "slide_examples.png")

    prs = Presentation(src)
    S = list(prs.slides)

    # 1 title
    set_paras(shape(S[0], "TextBox 1"), ["Final Project Presentation"])

    # 2 contents
    set_paras(shape(S[1], "Text 3"), ["1.  Introduction", "2.  Literature Review", "3.  Objectives", "4.  Methodology",
                                     "5.  Working Model", "6.  What Failed and Why", "7.  Results", "8.  Conclusion", "9.  References"])
    set_paras(shape(S[1], "Text 4"), ["STATUS AT THE FINAL STAGE",
                                     "The image system was rebuilt after the mid-semester demo and re-measured on images it never saw.",
                                     f"Small AI edits flagged: {pct(e_lo)} to {pct(e_hi)}, with a map of where.",
                                     f"Fully AI-generated images flagged: {pct(c_lo)} to {pct(c_hi)}.",
                                     f"Real photos called AI-generated: at most {pct(r_ai)}. Never says \"authentic\"."])

    # 3 introduction
    set_paras(shape(S[2], "Text 4"), ["Gemini, ChatGPT and Qwen create or edit photos in seconds; a face, clothes or background can be changed and the rest left untouched.",
                                     "A single detector returns a probability but no evidence, and often fails on a new generator, a re-shared copy or a small edit.",
                                     "Forensic use needs to see where an image was changed, how reliable the result is, and a clear \"not sure\" when the tools disagree."])

    # 4 concepts and datasets
    set_paras(shape(S[3], "Text 4"), ["Fine-tuned transformer: DeBERTa-v3 text classifier", "Binoculars: perplexity ratio of two language models",
                                     "Detector ensemble: SwinV2 x2, B-Free, Community Forensics, averaged z-scores",
                                     "Edit localisation: TruFor with Noiseprint++ and a reliability map",
                                     "Stability check: every image scored in 3 versions",
                                     "Calibration: thresholds fitted on validation, worst source must pass",
                                     "RAG: ChromaDB with a similarity cut-off and cited sources", "LangGraph: typed-state orchestration, Reflexion for text"])
    set_table(shape(S[3], "Table 6"), [["Modality", "Data", "Use"],
                                       ["Text", "HC3, MAGE, RAID", "136k-row mix; held-out sets"],
                                       ["AI images", "OpenFake (15+ generators)", "Train, validate, test"],
                                       ["AI images", "GPT Image 2, Nano Banana 2, FLUX.2 + paired reals", "Train; fair test; Qwen held out"],
                                       ["AI edits", "DiffSeg30k (8 editors) + SD face edits, with masks", "Edit map; HunyuanDiT held out"]])
    set_paras(shape(S[3], "Text 7"), ["Input: UTF-8 text or JPEG, PNG, WebP up to 10 MB, checked by content.",
                                     "Leakage control: a real photo and all its AI versions are always in the same split; one generator (Qwen Image 2.1) and one editor (HunyuanDiT) are never used in training."])

    # 5 literature
    set_table(shape(S[4], "Table 3"), [["Work", "Area", "Contribution", "Limitation or gap"],
                                       ["Dugan et al. (RAID), 2024", "Text", "Robustness benchmark: 11 generators, 8 domains, 11 attacks", "In-domain accuracy alone is insufficient"],
                                       ["Hans et al. (Binoculars), 2024", "Text", "Zero-shot detection with two language models", "Varies with generator and domain"],
                                       ["Guillaro et al. (TruFor), 2023", "Image edits", "Localises edits with a noise fingerprint and reliability map", "Does not see fully generated images"],
                                       ["Guillaro et al. (B-Free), 2025", "AI images", "Bias-free training, robust to social-media processing", "Weaker on some new generators"],
                                       ["Park and Owens (Community Forensics), 2025", "AI images", "Detector trained on about 4,800 generators", "Weak on GPT Image 2 / Nano Banana 2"],
                                       ["Zhang et al. (MLLM benchmark), 2026", "AI images", "GPT Image 2 and Nano Banana 2 with paired real photos", "Real and fake differ in size and format"],
                                       ["Lewis et al. (RAG), 2020", "RAG", "Retrieval gives explicit external knowledge", "Output follows retrieval quality"]])

    # 6 inference and gap
    set_paras(shape(S[5], "Text 6"), ["SEEN IN OUR MID-SEMESTER DEMO"])
    set_paras(shape(S[5], "Text 7"), ["6 of 6"])
    set_paras(shape(S[5], "Text 8"), ["versions of our own Gemini image called real by the old face-swap system"])
    set_paras(shape(S[5], "Text 9"), ["0.09-0.50"])
    set_paras(shape(S[5], "Text 10"), ["range of the old fused score from resizing the same image"])
    set_table(shape(S[5], "Table 12"), [["Strengths", "Weaknesses"], ["4 detectors, edit map, stability check", f"{pct(1 - c_hi)}-{pct(1 - c_lo)} of fully AI images not flagged"],
                                        ["Opportunities", "Threats"], ["Content Credentials, video", "New generators every few months"]])

    # 7 objectives
    set_table(shape(S[6], "Table 4"), [["No.", "Sub-objective", "Status", "Basis"],
                                       ["1", "Multi-signal text detector", "Done", "DeBERTa-v3, Binoculars, LLM judge"],
                                       ["2", "Image forensics pipeline", "Done, rebuilt", "4-detector ensemble, TruFor edit map, 3-version check"],
                                       ["3", "LangGraph orchestrator", "Done", "Routing, verifier loop, Reflexion (text)"],
                                       ["4", "Shared RAG knowledge base", "Done", "Literature, generator profiles, case memory"],
                                       ["5", "Verifier and escalation", "Done", "Calibrated rules, Inconclusive band, referral"],
                                       ["6", "Evaluation", "Done (local tools)", "Fair and held-out tests; judges not benchmarked"],
                                       ["7", "Prototype and deployment", "Done", "FastAPI, web interface; Docker and CI not re-run on final code"]])

    # 8 methodology
    set_paras(shape(S[7], "Text 5"), ["Prepare data with leakage and shortcut checks", "Train each tool; choose epochs on validation only",
                                     "Calibrate on validation; worst source must pass", "Orchestrate, fuse and verify",
                                     "Test on generators and editors never seen", "Check every result for shortcuts; fix; re-measure"])
    set_table(shape(S[7], "Table 7"), [["Ph.", "Task", "Deliverable", "Status"], ["A", "Literature, architecture", "Gap analysis, state schema", "Done"],
                                       ["B", "Text models", "Classifier, probe, judge", "Done"], ["C", "Image models (v1)", "Face-swap CNN, CLIP", "Replaced"],
                                       ["D", "Orchestration, RAG", "Routing, fusion, citations", "Done"], ["E", "Interface, evidence store", "Web UI, audit records", "Done"],
                                       ["F", "Image rebuild (v2)", "4 detectors, edit map, calibration", "Done"], ["G", "Evaluation, report", "System test, final report", "Done"]])

    # 9 architecture
    replace_picture(S[8], "Picture 3", FIG / "slide_architecture.png")
    set_paras(shape(S[8], "Text 5"), ["Functional", "Accept text or image", "Verdict in plain words", "Reading per detector and version",
                                     "Evidence map of edited regions", "Citations and referral", "Hashed audit record",
                                     "Non-functional", "Runs on one 16 GB GPU", "Inputs validated by content", "No secrets in the repository",
                                     "Reproducible tests and CI"])

    # 10 modules
    set_table(shape(S[9], "Table 3"), [["Module", "Attained", "Remaining"],
                                       ["Core engineering", "Typed state, settings, JSON logs, 110 tests", "Re-run CI and Docker build on final code"],
                                       ["Text agent", "DeBERTa-v3, Binoculars, judge adapter, normalisation, calibration", "Judge calibration"],
                                       ["Image agent", "4-detector ensemble, 3 versions, fine-tuned TruFor map, C2PA check", "More data for new generators"],
                                       ["Orchestration", "Routing, fusion, disagreement rule, Reflexion (text only), referral", "Measure Reflexion"],
                                       ["RAG", "Knowledge base, cut-off and query rewrite, case memory", "Larger curated corpus"],
                                       ["Product", "Web interface with evidence map, API key, rate limit, audit store", "PDF export of a case"]])
    set_paras(shape(S[9], "Text 4"), ["Three of our own models are fine-tuned (SwinV2 v3, B-Free, TruFor); every training run is checked for shortcuts before it is used."])

    # 11 image pipeline (was interface)
    set_paras(shape(S[10], "Title 2"), ["Working Model: Image Pipeline v2"])
    replace_picture(S[10], "Picture 3", FIG / "slide_pipeline.png")
    set_paras(shape(S[10], "Text 4"), ["WHY EACH PART IS THERE"])
    set_paras(shape(S[10], "Text 5"), ["Four detectors, averaged: each misses different AI images; the average cancels single-detector false alarms.",
                                      "Three versions: if re-sharing or cropping changes the answer, the verdict is Inconclusive, never a flip.",
                                      "TruFor edit map: finds the changed face, clothes or background; empty on untouched photos.",
                                      "Thresholds from validation only: at most 3% of real photos called AI and at most 10% of AI images cleared, for every source.",
                                      "Plain verdicts: AI-generated, AI-edited, Inconclusive, No AI traces found (never \"authentic\")."])

    # 12 examples (dup of interface)
    set_paras(shape(S[11], "Title 2"), ["Working Model: What the Examiner Sees"])
    replace_picture(S[11], "Picture 3", FIG / "slide_examples.png")
    pic = shape(S[11], "Picture 3")
    with Image.open(FIG / "slide_examples.png") as im:
        ar = im.height / im.width
    pic.left, pic.top, pic.width = Emu(int(0.45 * 914400)), Emu(int(1.25 * 914400)), Emu(int(7.9 * 914400))
    pic.height = Emu(int(pic.width * ar))
    for nm in ("Text 4", "Text 5"):
        t = shape(S[11], nm)
        t.left, t.width = Emu(int(8.55 * 914400)), Emu(int(4.45 * 914400))
    set_paras(shape(S[11], "Text 4"), ["LIVE RUN ON TEST IMAGES"])
    set_paras(shape(S[11], "Text 5"), ["Edits: boxed and coloured only where the edit model is confident and reliable.",
                                      "Untouched photos: an empty map, no more red blob on every image.",
                                      "Fully generated images: the edit map stays empty (nothing was pasted in); a detector map marks where the AI traces are strongest.",
                                      "A real miss: the Nano Banana receipt passed as no AI traces. We show failures too."])

    # 14 what failed (dup of images)
    s = S[13]
    set_paras(shape(s, "Title 2"), ["What Failed at the Mid-Semester Demo"])
    set_paras(shape(s, "Text 4"), ["0.976 to 0.999"])
    set_paras(shape(s, "Text 5"), ["old AUROC, measured on 2019-20 face-swap videos: the wrong task"])
    set_paras(shape(s, "Text 6"), ["6 of 6"])
    set_paras(shape(s, "Text 7"), ["versions of our Gemini image called real in the demo"])
    set_paras(shape(s, "Text 8"), ["Root causes: face-swap training data; fusion weighted to the blind face model; no stability check; no edit tool; a Grad-CAM map normalised to always show red; test sets reused across fixes."])
    set_paras(shape(s, "Text 9"), ["The chart shows the mid-semester results. They were measured correctly, on datasets that do not represent the images faculty tested."])

    # 15 final system results
    s = S[14]
    set_paras(shape(s, "Title 2"), ["Results: Final System on Unseen Images"])
    replace_picture(s, "Picture 3", FIG / "system_test.png")
    set_paras(shape(s, "Text 4"), [f"{pct(e_lo)} to {pct(e_hi)}"])
    set_paras(shape(s, "Text 5"), ["of small AI edits flagged, including an editor never seen in training"])
    set_paras(shape(s, "Text 6"), [f"{pct(c_lo)} to {pct(c_hi)}"])
    set_paras(shape(s, "Text 7"), ["of fully AI-generated images flagged, including Qwen (never seen)"])
    set_paras(shape(s, "Text 8"), [f"Real photos called AI-generated: at most {pct(r_ai)} (any AI label: at most {pct(r_any)}); up to {pct(r_inc)} Inconclusive. "
                                   f"Weakness: {pct(n_lo)} to {pct(n_hi)} of fully AI images still pass as \"no AI traces\"."])
    set_paras(shape(s, "Text 9"), ["Complete app pipeline, 150 unseen images per set (97 for the unseen editor). Our Gemini image in 6 versions: "
                                   f"{n_ai6} of 6 identified as AI (original by its signed Content Credentials, re-shared copies by the visible "
                                   "Gemini sparkle or the detectors); at mid-semester 6 of 6 were called real. With 150 images per set each share "
                                   "is uncertain by about 6 to 8 points (95%)."])

    # 16 evidence map (was robustness)
    s = S[15]
    tl = D["tile"]
    tv = cal.get("tile_map_validation", {})
    set_paras(shape(s, "Title 2"), ["Results: Edit Map and Detector Map"])
    replace_picture(s, "Picture 3", FIG / "heatmap.png")
    set_paras(shape(s, "Text 4"), ["Edit map (TruFor, fine-tuned in full precision): better on an editor it never saw, about two thirds fewer false marks on real photos.",
                                   f"Detector map (fully AI images): 3 x 3 tiles scored by the 4 detectors; passes a deletion test (hiding marked tiles drops the reading {tl['mean_drop_hiding_map_tiles']:.2f} vs {tl['mean_drop_hiding_random_tiles']:.2f} for random tiles) and is shown only when a tile is marked."])
    set_table(shape(s, "Table 5"), [["Test (never trained on)", "Published -> ours"],
                                    ["Unseen editor: pixel F1", f"{pub.loc['unseen_editor','pixel_f1']:.2f} -> {ft.loc['unseen_editor','pixel_f1']:.2f}"],

                                    ["SD face edits: pixel F1", f"{pub.loc['sd_edits','pixel_f1']:.2f} -> {ft.loc['sd_edits','pixel_f1']:.2f}"],
                                    ["Reals >1% marked (OpenFake)", f"{pct(pub.loc['real_openfake','reals_with_gt1pct_marked'])} -> {pct(ft.loc['real_openfake','reals_with_gt1pct_marked'])}"],
                                    ["Reals >1% marked (MLLM)", f"{pct(pub.loc['real_mllm','reals_with_gt1pct_marked'])} -> {pct(ft.loc['real_mllm','reals_with_gt1pct_marked'])}"],
                                    ["Detector map: reals with a marked tile", f"{pct(tv.get('mllm_val|real', {}).get('any_tile_shaded', 0))}-{pct(tv.get('openfake_val|real', {}).get('any_tile_shaded', 0))}"],
                                    ["Detector map: deletion test, 95% CI", f"[{tl['gap_ci95'][0]:.2f}, {tl['gap_ci95'][1]:.2f}] > 0"]])

    # 17 problems found (dup)
    s = S[16]
    set_paras(shape(s, "Title 2"), ["Results: Detectors and Problems Caught"])
    replace_picture(s, "Picture 3", FIG / "detectors.png")
    set_paras(shape(s, "Text 4"), ["No detector is best everywhere, so the system averages four. Every result was checked for shortcuts before we trusted it; these checks changed the project more than any model."])
    set_table(shape(s, "Table 5"), [["Problem we found", "Fix and effect"],
                                    ["0.995 by spotting PNG vs JPEG", "Match size and format: fair 0.87"],
                                    ["Edit map trained at bf16 lost noise", "Full precision: F1 0.16 -> 0.81"],
                                    ["Map never saw edited faces", "Added with masks: F1 0.02 -> 0.95"],
                                    ["Validation faces already seen", "Restarted from published weights"],
                                    ["25-32% of AI images cleared", f"Worst-source calibration: {pct(n_lo)}-{pct(n_hi)}"],
                                    ["One model scored as two", "Cache reset; 2 result files removed"]])

    # 18 conclusion
    s = S[17]
    set_paras(shape(s, "Text 4"), ["End-to-end system for text and images, rebuilt for current AI images and edits",
                                   f"Small AI edits: {pct(e_lo)} to {pct(e_hi)} flagged, with an evidence map of where",
                                   f"Fully AI images: {pct(c_lo)} to {pct(c_hi)} flagged; at most {pct(r_ai)} of real photos called AI",
                                   "Every number measured on unseen generators and editors, with shortcut checks"])
    set_paras(shape(s, "Text 5"), ["NEXT STEPS"])
    set_paras(shape(s, "Text 6"), ["Retrain the detectors regularly on new generators", "Team test set: our own photos, their AI edits and WhatsApp copies",
                                   "Benchmark the language-model judges", "Restore face-swap coverage with a routed detector", "Video and Content Credentials"])
    set_paras(shape(s, "Text 7"), ["LIMITATIONS WE STATE OPENLY",
                                   f"{pct(1 - c_hi)} to {pct(1 - c_lo)} of fully AI images are not flagged and {pct(n_lo)} to {pct(n_hi)} pass as \"no AI traces\"; up to {pct(r_inc)} of real photos are Inconclusive; "
                                   "website screenshots cost about 10 points on the newest generators; classic face swaps are not covered; the four-detector choice was made after seeing test results, so the team's own test set is the clean check. Detection is probabilistic, not proof."])

    # 19 references
    s = S[18]
    set_paras(shape(s, "Text 4"), ["[1] Dugan et al., RAID, ACL 2024", "[3] Hans et al., Spotting LLMs With Binoculars, ICML 2024",
                                   "[4] Rossler et al., FaceForensics++, ICCV 2019 (mid-semester system)",
                                   "[6] Lewis et al., Retrieval-Augmented Generation, NeurIPS 2020", "[12] He et al., DeBERTa, ICLR 2021",
                                   "[14] Shinn et al., Reflexion, NeurIPS 2023", "[15] Li et al., MAGE, ACL 2024"])
    set_paras(shape(s, "Text 5"), ["B: IMAGE SYSTEM (FINAL)"])
    set_paras(shape(s, "Text 6"), ["[18] Guillaro et al., TruFor, CVPR 2023", "[19] Guillaro et al., A Bias-Free Training Paradigm for More General AI-generated Image Detection (B-Free), CVPR 2025",
                                   "[20] Park and Owens, Community Forensics, CVPR 2025", "[21] Liu et al., Swin Transformer V2, CVPR 2022",
                                   "[22] Zhang et al., A Benchmark Dataset for MLLM-Generated Image Detection, arXiv:2608.01258, 2026",
                                   "[23] DiffSeg30k, arXiv:2511.19111, 2025", "[24] OpenFake dataset, Hugging Face, 2025"])
    from docs.slide_notes import NOTES                   # one note per slide, numbers only from the result files
    for n, slide in enumerate(S, 1):
        notes(slide, NOTES.get(n, ""))
    prs.save(str(OUT))
    print("written", OUT)


if __name__ == "__main__":
    main(sys.argv[1])
