---
modality: image
---
# Content Credentials (C2PA) and provenance metadata

Content Credentials (the C2PA standard) embed a signed manifest in an image file. The manifest lists who created the file, with which software, and what actions were applied. The IPTC digital source type `trainedAlgorithmicMedia` is the standard label for media created by a generative model; several AI generators (for example Microsoft Bing Image Creator and other major image services) write it automatically.

## How to read it
- A manifest that declares `trainedAlgorithmicMedia` is a strong statement of AI origin from the tool that made the file.
- Validation matters: a "Trusted" state means the signing chain is on the verifier's trust list. "Invalid" or "untrusted" often means the issuer is simply not on the local trust list, not that the file was forged, but it means the declaration is unauthenticated.
- A pixel-hash mismatch means the image was modified after it was signed.

## Limits
Metadata is easily stripped (screenshots, social-media re-uploads, format conversion). The absence of Content Credentials says nothing about authenticity. Presence of a credential on a real photograph is also possible if the photo was edited with a Content-Credentials-aware tool.

## Provenance chains (measured in this project)
A file can carry several linked manifests: each tool that re-saves the image adds a manifest and lists the previous one as an ingredient. The AI declaration (digital source type "trainedAlgorithmicMedia") is often in an earlier manifest, not in the outermost one. The team's Gemini image is an example: the outer manifest only says "added visible watermark, converted to PNG", while earlier manifests record "created by ChatGPT", "created by Google Generative AI" and "applied imperceptible SynthID watermark". The system therefore follows the whole chain.
Measured on original files from the MLLM dataset: 37 of 40 GPT Image 2 files and 39 of 40 Nano Banana 2 files declare AI generation; 0 of 40 real photos do. Re-sharing through WhatsApp, screenshots and most re-saves remove the credentials, so their absence says nothing.

## Visible watermarks
Gemini can stamp a semi-transparent four-point sparkle in the bottom-right corner. The system's sparkle finder matched 0 of 2,852 real photos and 0 of 957 other AI images on test data, and 3.9% of Nano Banana 2 images (most dataset images carry no visible sparkle). A visible logo survives resizing and re-sharing but can be cropped out, painted over or added by anyone, so it is treated as evidence, not proof.
