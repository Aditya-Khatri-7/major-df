---
modality: image
---
# Whole-image AI detectors used by the image pipeline (v2)

The image agent averages four whole-image detectors. Each detector's score is turned into a z-score against the same detector's scores on real photographs, so "z = 2" means "as unusual as the top few percent of real photos" for every detector.

- SwinV2 v2: a Swin Transformer V2 classifier fine-tuned on OpenFake (more than fifteen recent generators). Strongest on the OpenFake family.
- SwinV2 v3: the same model fine-tuned again on GPT Image 2, Nano Banana 2, FLUX.2, Stable Diffusion face edits and DiffSeg repainted images, with every AI image resized and JPEG-compressed like its paired real photo so that file format cannot be used as a shortcut.
- B-Free (Guillaro et al., CVPR 2025), fine-tuned by the project on the same mix. The published weights were close to chance on the fair GPT Image 2 / Nano Banana 2 test (AUROC 0.49); the fine-tuned version reached 0.95 there and 0.91 on the unseen Qwen Image 2.1 generator.
- Community Forensics (Park and Owens, CVPR 2025), trained by its authors on about 4,800 generators; strongest on AI-edited faces.

No single detector was best on every test set, and averaging z-scores was more consistent than taking the maximum or fitting a combiner. A CLIP-feature probe was tested as a fifth detector and rejected: it did not improve the end-to-end test beyond noise and raised false alarms on real photos.

## How to read the readings
- A high reading from several detectors on every version of the image (original, re-shared copy, crop) supports "AI-generated".
- Readings that change between versions mean the evidence is not stable; the verifier then answers Inconclusive.
- Low readings mean only that these detectors found nothing; they are not proof that the image is authentic.
