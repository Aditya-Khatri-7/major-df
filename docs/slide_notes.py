"""Speaker notes for the final deck, one per slide (1-based slide number).

Every number here is also on the slide it belongs to, and comes from the result files the slide builder reads
(eval/results/system_test_summary_ft2b.csv, trufor_bench.csv, gemini_variants_final.json, degradation_study.csv,
tile_faithfulness, text_final). Do not add a number here that is not on the slide or in a result file.

Used by docs/build_final_slides.py, and by docs/apply_slide_notes.py to update an existing deck without rebuilding it.
"""

NOTES = {
    2: "Outline. The box on the right is the one-line honest status of the final system: strong on small AI edits "
       "(95.9 to 98.0 percent flagged), about two thirds of fully AI images flagged (64.7 to 71.3 percent), and very few "
       "real photos called AI-generated (at most 2.7 percent). The system never says a file is authentic; the best it "
       "says is 'no AI traces found'.",

    3: "The problem. Tools like Gemini, ChatGPT and Qwen now make or edit a photo in seconds, and often only one part is "
       "changed, such as a face, clothes or the background. A single detector gives a number but no evidence, and it "
       "fails on new generators, re-shared copies and small edits. For forensic use the examiner needs three things: "
       "where the image was changed, how reliable the answer is, and an honest 'not sure' when the tools disagree. "
       "That is the problem statement in the box.",

    4: "Left: the methods the final system really uses. Text: a fine-tuned DeBERTa-v3 classifier plus Binoculars. "
       "Images: four whole-image detectors averaged, TruFor for edit maps, every image scored in three versions, and "
       "thresholds fitted on validation data only. Right: the data. The key design point is leakage control: a real "
       "photo and all its AI versions always stay in the same split, and one generator (Qwen Image 2.1) and one editor "
       "(HunyuanDiT) are never used in training, so we can show results on tools the system has never seen.",

    5: "Related work, in one line each. RAID and Binoculars for text; TruFor for edit localisation; B-Free and "
       "Community Forensics as modern whole-image detectors; the MLLM benchmark for GPT Image 2 and Nano Banana 2 "
       "images with paired real photos; and RAG for grounding answers in retrieved knowledge. The last column is what "
       "each one does not solve. Note the MLLM limitation: its real and fake images differ in size and format, which "
       "we found and corrected ourselves (slide 17).",

    6: "What the literature tells us: accuracy depends on the data distribution, different signals fail in different "
       "places, and an explanation must be tied to evidence. The gap is a single workflow for text and images that "
       "combines tools, cites retrieved knowledge and checks disagreement before answering. On the right is our own "
       "evidence of that gap: at mid-semester the old face-swap system called all 6 versions of our Gemini image real, "
       "and resizing the same image moved its score anywhere from 0.09 to 0.50. The SWOT keeps the main weakness "
       "visible: 28.7 to 35.3 percent of fully AI images are still not flagged.",

    7: "The main objective and the seven sub-objectives with honest status. The image pipeline is marked 'done, "
       "rebuilt' because the mid-semester version was replaced. Two items carry a caveat on purpose: evaluation is "
       "complete for the local tools, but the language-model judges were not benchmarked; and Docker and CI files "
       "exist but were not re-run on the final code.",

    8: "How we worked: build, measure on held-out data, check the result for shortcuts, fix, measure again. Epochs "
       "are chosen on validation only, and thresholds are fitted on validation so that the worst data source must "
       "still pass. Phase C, the face-swap image models, is marked 'Replaced': that is the system that failed at "
       "mid-semester. Phase F is the rebuild.",

    9: "The architecture as built. A request is checked by content (not by file name), routed by type, scored by "
       "independent tools, given cited reference material from the knowledge base, reconciled by the verifier, and "
       "written to a hashed audit record. The verifier has four image answers: AI-generated, AI-edited, Inconclusive, "
       "and no AI traces found. On the right are the functional and non-functional requirements.",

    10: "Module by module: what is built and what remains. The remaining items are honest: CI and the Docker build "
        "were not re-run on the final code; the text judge is not calibrated and Reflexion is not measured; and the "
        "image detectors need fresh data from the newest generators. Three of our models are fine-tuned (SwinV2 v3, "
        "B-Free and TruFor), and every training run was checked for shortcuts before it was used.",

    11: "Why each part of the image pipeline exists. Four detectors: each misses different AI images, and averaging "
        "cancels a single detector's false alarm. Three versions of every image (as given, a re-shared copy, and a "
        "centre crop): if the answer changes between versions, the verdict is Inconclusive instead of flipping. TruFor "
        "draws the map of edited regions and stays empty on untouched photos. Thresholds come from validation data "
        "only. Content Credentials and the visible Gemini sparkle are checked as extra provenance clues. Reflexion is "
        "used for text only; images never take that step.",

    12: "This is what the examiner sees, from a live run on test images. For an edit, the box and colour appear only "
        "where the edit model is confident. For an untouched photo the map is empty, unlike the old Grad-CAM map that "
        "showed red on every image. For a fully generated image the edit map is empty because nothing was pasted in, "
        "and a detector map marks the tiles where AI traces are strongest. We also show a real miss: a Nano Banana "
        "receipt image passed as 'no AI traces'.",

    13: "Text results, unchanged since mid-semester. AUROC 0.957 to 0.998 on five held-out sets, including an unseen "
        "generator and unseen attacks. At a strict 1 percent false-positive budget the hardest sets are caught 58 to "
        "61 percent of the time. On the cases the system decides, accuracy is 92 to 99.6 percent, and 30 to 52 percent "
        "are referred to a person. Two honest points: input normalisation alone fixed the homoglyph attack (AUROC 0.72 "
        "to 0.99), and Binoculars adds no accuracy, so its weight is capped at 0.10.",

    14: "What failed at mid-semester, said plainly. The old image system scored 0.976 to 0.999 AUROC, but on 2019-20 "
        "face-swap videos, which is the wrong task for today's AI images. In the demo it called all 6 versions of our "
        "Gemini image real. Root causes: face-swap training data, fusion weighted to the blind face model, no "
        "stability check, no edit tool, a Grad-CAM map normalised to always show red, and test sets reused across "
        "fixes. Those numbers were measured correctly, on the wrong data. Everything after this slide is the rebuilt "
        "system.",

    15: "The final system end to end, through the real app, on images it never saw: 150 per set, 97 for the unseen "
        "editor. Small AI edits: 95.9 to 98.0 percent flagged, including an editor held out of training. Fully AI "
        "images: 64.7 to 71.3 percent flagged, including Qwen, a generator never seen. Real photos: at most 2.7 "
        "percent called AI-generated, at most 5.3 percent given any AI label (edited or generated), and up to 22.0 percent "
        "Inconclusive. With 150 images per set, each share is uncertain by about 6 to 8 points. The weakness: 10.7 to 14.0 percent of fully "
        "AI images still pass as 'no AI traces'. Our own Gemini image: 6 of 6 versions now identified as AI, the "
        "original by its signed Content Credentials, the re-shared copies by the visible Gemini sparkle or the "
        "detectors. At mid-semester all 6 were called real.",

    16: "The two maps. Edit map: TruFor fine-tuned in full precision. On the unseen editor pixel F1 rose from 0.74 to "
        "0.88, and on SD face edits from 0.78 to 0.95. Real photos with more than 1 percent of pixels marked fell from "
        "63.0 to 24.3 percent on OpenFake, and from 76.0 to 19.7 percent on MLLM. Detector map, for fully AI images: "
        "the image is split into 3 by 3 tiles scored by the four detectors. Only 2.8 to 4.9 percent of real photos "
        "show any marked tile. It passed a deletion test: hiding the marked tiles lowers the reading by 0.37, hiding "
        "random tiles by 0.09, with a 95 percent interval of 0.17 to 0.40 for the gap. It is shown only when at least "
        "one tile is marked.",

    17: "No single detector is best everywhere, which is why we average four. The table is the most important part of "
        "the project: problems we found in our own results before trusting them. A detector scored 0.995 by spotting "
        "PNG versus JPEG; with size and format matched the fair score is 0.87. The edit map lost its noise signal when "
        "trained at bf16; full precision took F1 from 0.16 to 0.81. Adding edited faces with masks took face F1 from "
        "0.02 to 0.95. Worst-source calibration cut AI images wrongly cleared from 25-32 percent to 10.7-14.0 percent. "
        "And a caching bug had scored one model as two; it was fixed and the two result files removed.",

    18: "Conclusion. The system is end to end for text and images, rebuilt for current AI images and edits. Small edits "
        "95.9 to 98.0 percent flagged with a map; fully AI images 64.7 to 71.3 percent flagged; at most 2.7 percent of "
        "real photos called AI. The limitations are on the slide in our own words: about a third of fully AI images "
        "are not flagged, website screenshots cost about 10 points on the newest generators, classic face swaps are "
        "not covered, and the four-detector choice was made after seeing test results, so the team's own test set is "
        "the clean check. Next steps: retrain on new generators, build the team test set, and benchmark the judges. "
        "Detection is probabilistic evidence, not proof.",

    19: "References. Section A is the work cited from the synopsis and the text system; FaceForensics++ is listed "
        "because it was the mid-semester data. Section B is the final image system: TruFor, B-Free, Community "
        "Forensics, SwinV2, the MLLM benchmark, DiffSeg30k and OpenFake.",

    20: "Thank you. We are happy to run any image or text live through the system, including your own.",
}
