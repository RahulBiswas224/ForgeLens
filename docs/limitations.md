# Limitations

These are known and expected for a prototype. Add what you find in your own experiments.

- **Compression and resizing weaken the clues.** ELA and noise analysis rely on traces that heavy JPEG
  compression, screenshots and resizing destroy.
- **The classical scores are heuristics.** They are not calibrated probabilities. Fusion and per-method
  thresholds compensate, but they are only as good as the validation set.
- **ELA suits JPEG images.** On PNG files or already heavily recompressed images it can mislead.
- **Copy-move can be fooled by repeated patterns.** Bricks, windows, text and grass produce matches
  without any forgery. RANSAC verification reduces this but does not remove it.
- **The CNN may not generalise.** A model trained on one dataset can fail on another dataset or on
  fakes from a generator it never saw. Cross-dataset testing measures this.
- **Grad-CAM is a pointer, not an outline.** It is coarse (7 x 7 features) and shows what influenced
  the model, not the exact edited pixels.
- **Genuine edits look suspicious.** Brightness changes, cropping and sharpening are not forgeries but
  can raise the score.
- **Public datasets are narrow.** They cover limited cameras, scenes and faces.
- **Attackers can adapt.** Anyone who knows how the detector works can try to hide traces. Robustness
  against deliberate attacks is not covered in Phase 1.
- **Images only.** There is no video or audio analysis.
- **Results are probabilities, not proof.** The output should always be reviewed by a person.
