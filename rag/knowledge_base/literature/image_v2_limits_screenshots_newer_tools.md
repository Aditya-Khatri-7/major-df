---
modality: image
---
# Known limits: new generators, screenshots and re-compression

Public benchmarks agree that AI-image detectors lose accuracy when images are re-compressed, resized or captured as screenshots (TextFake, AIGIBench, AI-GenBench), and that detectors generalise poorly to generators released after their training data. Commercial services keep their accuracy mainly by retraining continuously on images from each new generator.

Measured in this project (validation images, the whole image pipeline):
- GPT Image 2, Nano Banana 2 and FLUX.2 images were flagged as AI-generated 67% of the time as given and 57% as simulated website screenshots; the share wrongly reported as "no AI traces" rose from 10% to 14.5%.
- Images from the OpenFake generators changed little (90% to 87% flagged).
- Real photographs were not affected by the screenshot simulation.
- A GPT Image 2.6 picture captured as a website screenshot (525 x 706 px) scored just below the "clear" threshold and was missed.

## Practical guidance
- Treat "no AI traces found" on a small, screenshot-like or heavily compressed image with extra caution.
- Ask for the original file: originals from many AI tools carry Content Credentials, which a screenshot removes.
- Newer generator versions than the training data are the main cause of missed AI images; the remedy is retraining on fresh examples.
