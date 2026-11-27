---
modality: image
---
# The detector map: where the whole-image detectors find an image most AI-like

The detector map splits the image into a 3 x 3 grid and scores each tile with the same four whole-image detectors. A tile is shaded only when its reading reaches a threshold fitted on real photographs (at most 5% of real validation photos show any shaded tile); the shade and the printed number grow with the reading on a fixed scale.

Heatmaps for AI-generated images are often not faithful explanations (see "Explaining AI-Image Detection: What the Heatmap Actually Shows"). The project therefore ran a deletion test before using the map: on validation AI images, hiding the shaded tiles lowered the whole-image reading by 0.37 on average, against 0.09 for hiding the same number of random tiles (95% interval of the difference 0.17-0.40).

## Reading the detector map
- Shaded tiles show where the AI evidence is strongest; most tiles shaded means traces across the whole image.
- No map is shown when no tile reaches the threshold; the verdict then rests on the whole-image reading alone.
- The map is approximate: a tile shows less context than the whole image the verdict is based on.
