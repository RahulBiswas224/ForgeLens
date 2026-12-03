# Architecture

## Pipeline

```
 uploaded image
       |
       v
 +--------------+
 | preprocessing|   cap the size, keep the aspect ratio
 +--------------+
       |
       +-------------------------------+
       v                               v
 +--------------------+        +--------------------+
 | classical module   |        | deep learning      |
 |  - ELA             |        |  - CNN probability |
 |  - noise residual  |        |  - Grad-CAM        |
 |  - copy-move (ORB) |        |    heatmap + mask  |
 +--------------------+        +--------------------+
       |                               |
       +---------------+---------------+
                       v
               +----------------+
               | fusion         |   w * classical + (1 - w) * cnn
               | + threshold    |
               +----------------+
                       |
                       v
     verdict, score, heatmap, mask, forensic maps, PDF report
```

If no trained CNN exists, the right-hand branch is skipped and the dashboard says so.

## Where the code lives

| Piece | File |
|---|---|
| Shared settings | `forgelens/config.py` |
| ELA map, score, mask | `forgelens/classical/ela.py` |
| Noise residual and score | `forgelens/classical/noise.py` |
| Copy-move matching | `forgelens/classical/copy_move.py` |
| CNN, transforms, checkpoints | `forgelens/deep/model.py` |
| Dataset loader | `forgelens/deep/dataset.py` |
| Grad-CAM | `forgelens/deep/gradcam.py` |
| Score combination and tuning | `forgelens/fusion.py` |
| The pipeline itself | `forgelens/pipeline.py` |
| Metrics | `forgelens/metrics.py` |
| Experiment helpers | `forgelens/evaluation.py` |
| EXIF reading | `forgelens/metadata.py` |
| PDF report | `forgelens/report.py` |
| Dashboard | `app.py` |

## Design decisions

**Classical scores are heuristics.** ELA, noise and copy-move each produce a number between 0 and 1,
but that number is a rough scale, not a probability. So thresholds are never fixed by hand.
`scripts/tune_fusion.py` picks them on the validation set, and the test set is only used for reporting.

**Fusion is a simple weighted average.** It is easy to explain and easy to tune (one weight).
A learned combiner such as logistic regression is a sensible Phase 2 upgrade.

**Grad-CAM is written by hand.** It is about 40 lines and avoids a dependency whose API changes between
versions. It hooks the last convolutional block and works for both supported backbones.

**The CNN sees a resized image.** Resizing to 224 x 224 slightly changes pixel statistics, which is a
known trade-off in forensic work. The classical modules work on the image closer to its original size
for exactly this reason.

**Splits are grouped.** `prepare_splits.py` keeps all images from the same source in one split so the
test set cannot contain a near-copy of a training image.

**One pipeline, many front ends.** The dashboard, the experiment scripts and the tests all call
`ForgeLensPipeline`. That is what makes the Phase 2 API a thin wrapper rather than a rewrite.
