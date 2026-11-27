---
modality: image
---
# Finding edited regions: the TruFor edit map

TruFor (Guillaro et al., CVPR 2023) looks for traces of local manipulation inside a photograph. It combines the RGB image with Noiseprint++, a learned camera-noise fingerprint, and outputs three things: a manipulation map, a reliability map (where it can or cannot judge), and an image-level integrity score.

The project fine-tuned TruFor on DiffSeg30k (local edits by eight diffusion editors with pixel masks) and on Stable Diffusion face edits. Training had to run in full precision: reduced (bf16) precision erased the faint camera-noise signal and made the model blind to small edits. On images never used in training, the fine-tuned map reached a pixel F1 of 0.88 on edits by an editor held out of training (HunyuanDiT; the published weights scored 0.74) and 0.95 on small face edits, while the share of real photos with any marked area fell from 63-76% to 20-24%.

## Reading the edit map
- Colour appears only where the manipulation probability is 0.5 or more and TruFor says the area is reliable; the colour scale is fixed, so a clean photo shows no colour.
- Grey areas are places TruFor cannot judge (for example strong blur or heavy compression).
- An empty edit map on an image the detectors call AI-generated is expected: an image made entirely by AI has no boundary between real and edited pixels, so there is no region to outline.
