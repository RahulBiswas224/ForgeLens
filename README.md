# ForgeLens: Image Forgery Detection (Phase 1 prototype)

ForgeLens checks whether an image has been tampered with and shows where. It combines classical image
forensics (ELA, noise analysis, copy-move matching) with a CNN classifier and a Grad-CAM heatmap, and
presents everything in a small Streamlit dashboard.

> **Project status**
> This repository is **Phase 1: a working prototype** (BCA Honours lab project).
> I plan to implement **Phase 2 in my final-year Project 3**, which will turn it into a full application
> (API, database, login, AI-generated image detection, adversarial robustness, deployment).
> The rest of the planned work is described in [docs/phase2_roadmap.md](docs/phase2_roadmap.md) and is
> **not built yet**.

Author: Rahul Biswas | Guide: [Guide name] | College: [College name]

Repository: https://github.com/RahulBiswas224/ForgeLens

---

## What it does

- Decides **Real or Forged** for an uploaded image and gives a score between 0 and 1.
- Shows **where** the edit probably is: a Grad-CAM heatmap and a binary tamper mask.
- Lets you choose **classical only, CNN only, or fusion**, and tune the sensitivity threshold.
- Shows the evidence behind the score: **ELA map, noise residual, copy-move matches**.
- Reads **image metadata** (EXIF) and times every stage.
- Runs a **robustness test** on the uploaded image (JPEG quality, resizing, blur, noise).
- Exports a **PDF report**.
- Includes scripts for the experiments a project report needs: method comparison, ablation,
  robustness, cross-dataset testing, timing and failure analysis.

It works without a trained CNN too. In that case it uses the classical modules only and says so.

## How it works

```
image -> preprocessing -> classical module (ELA, noise, copy-move) --+
                       -> CNN + Grad-CAM -----------------------------+-> fusion -> verdict + evidence
```

| Module | Idea |
|---|---|
| ELA | Re-save as JPEG and see which regions react differently |
| Noise residual | Pasted regions often carry a different noise level |
| Copy-move | ORB keypoints matched inside the image, verified with RANSAC |
| CNN | EfficientNet-B0 or ResNet-18, pretrained on ImageNet, fine-tuned on your data |
| Grad-CAM | Heatmap of the regions that pushed the CNN towards "forged" |
| Fusion | `w * classical + (1 - w) * cnn`, with `w` and thresholds tuned on validation data |

More detail in [docs/architecture.md](docs/architecture.md).

## Quick start

Python 3.10 or newer is recommended.

```bash
# 1. get the code and create an environment
git clone https://github.com/RahulBiswas224/ForgeLens.git
cd ForgeLens
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. try it without downloading anything (synthetic demo data)
python scripts/make_demo_data.py
python scripts/train.py --train-csv data/splits/demo/train.csv --val-csv data/splits/demo/val.csv --epochs 3
python scripts/tune_fusion.py --val-csv data/splits/demo/val.csv

# 3. open the dashboard
streamlit run app.py
```

You can also open the dashboard straight away, before training anything. It will run the classical
modules only. Six sample images are in `demo/images/`.

> The demo data exists only to check that the code runs. A CNN trained on it will not learn much and the
> numbers mean nothing for a report. Use real datasets for your results.

On a computer without a GPU, training on a few thousand images takes a while. Use Google Colab for the
training step: follow [docs/colab_training_guide.md](docs/colab_training_guide.md) or open
`notebooks/train_on_colab.ipynb`, then copy `models/best.pt` and `models/fusion.json` back.

## Using real datasets

```bash
# arrange the dataset as data/raw/casia/real and data/raw/casia/fake, then:
python scripts/prepare_splits.py --root data/raw/casia --out data/splits/casia

python scripts/train.py --train-csv data/splits/casia/train.csv --val-csv data/splits/casia/val.csv --epochs 10
python scripts/tune_fusion.py --val-csv data/splits/casia/val.csv
python scripts/evaluate.py --test-csv data/splits/casia/test.csv --name casia
```

See [docs/dataset_guide.md](docs/dataset_guide.md) for datasets, folder layout and how to avoid data leakage.

## Experiments

| ID | What it answers | Script |
|---|---|---|
| E1 to E3 | Classical vs CNN vs fusion | `scripts/evaluate.py` |
| E4 | Ablation: what each module adds | `scripts/evaluate.py` |
| E5 | Robustness to JPEG, resize, blur, noise | `scripts/robustness.py` |
| E6 | Cross-dataset generalisation | `scripts/cross_dataset.py` |
| E7 | Mask quality (IoU, Dice) | `forgelens/metrics.py` |
| E8 | Time per stage | `scripts/timing.py` |
| E9 | Failure cases | `scripts/failure_cases.py` |

Commands and how to read the results are in [docs/experiments.md](docs/experiments.md).

## Results

Fill these in after running the experiments on your real datasets. The numbers below are intentionally
empty: results from the demo data are not meaningful.

**Methods on the test split**

| Method | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| ELA | | | | | |
| Noise residual | | | | | |
| Copy-move | | | | | |
| Classical (mean) | | | | | |
| CNN | | | | | |
| Fusion | | | | | |

**Cross-dataset**

| Trained on | Tested on | F1 | AUC |
|---|---|---|---|
| | | | |

**Timing (CPU or GPU, state which)**

| Stage | Mean ms |
|---|---|
| ELA | |
| Noise | |
| Copy-move | |
| CNN | |
| Grad-CAM | |
| Total | |

## The dashboard

Run `streamlit run app.py` from the repository root.

- **Sidebar:** upload, detection mode, threshold (tuned value or manual slider), Analyze button.
- **Main view:** verdict, score, original image, heatmap and tamper mask.
- **Tabs:** Scores, Forensic maps, Metadata, Robustness (re-analyses your image under degradations),
  Timing.
- **Download PDF report** at the bottom.

## Project structure

```
ForgeLens/
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- app.py                       Streamlit dashboard
|-- forgelens/
|   |-- config.py                shared settings
|   |-- pipeline.py              the full analysis pipeline
|   |-- fusion.py                score combination and tuning
|   |-- evaluation.py            helpers for the experiment scripts
|   |-- metrics.py  metadata.py  report.py  plots.py  utils.py
|   |-- classical/               ela.py  noise.py  copy_move.py
|   `-- deep/                    model.py  dataset.py  gradcam.py
|-- scripts/                     make_demo_data, prepare_splits, train, tune_fusion,
|                                evaluate, robustness, cross_dataset, timing, failure_cases
|-- notebooks/                   train_on_colab.ipynb
|-- tests/                       pytest suite
|-- docs/                        architecture, dataset guide, experiments, Colab training guide,
|                                demo script, limitations, Phase 2 roadmap
|-- demo/images/                 six sample images
|-- data/                        raw/ and splits/ (not tracked by git)
|-- models/                      best.pt and fusion.json (not tracked by git)
`-- results/                     tables/, figures/, failure_cases/
```

## Tests

```bash
python -m pytest -q tests
```

The tests use images that ship with scikit-image, so they run offline and need no datasets.

## Tested with

Python 3.12, NumPy 2.5, PyTorch 2.15 (CPU), torchvision 0.29, OpenCV 5.0, scikit-image 0.26,
scikit-learn 1.9, Streamlit 1.67. The test suite, the demo data pipeline, all scripts and the dashboard
(through Streamlit's headless test runner) were run on the demo data. **The project has not yet been run
on the real datasets**, so no accuracy claims are made here. The lower bounds in `requirements.txt` are
approximate. The Colab notebook has not been run on Colab itself; its script commands are the ones tested here,
but the dataset download cells depend on how your dataset is laid out, so expect to edit them.

## Limitations

The main ones: compression and resizing weaken the forensic clues, the classical scores are heuristics,
the CNN may not generalise to unseen datasets or generators, and Grad-CAM is a pointer rather than an
exact outline. The full list is in [docs/limitations.md](docs/limitations.md).

Results are probabilities from a prototype, not proof, and should be reviewed by a person.

## Phase 1 and Phase 2

This repository is Phase 1. I plan to implement Phase 2 in my final-year Project 3. Nothing in the Phase 2
column exists yet.

| Area | Phase 1 (this repository) | Phase 2 (final-year Project 3, planned) |
|---|---|---|
| Detection | ELA, noise residual, copy-move, CNN, Grad-CAM, weighted fusion | AI-generated image detection (frequency features plus CNN, tested on at least two generators); a learned fusion model |
| Security testing | Robustness to JPEG, resizing, blur and noise | Adversarial robustness: attack the detector (for example FGSM), then harden it |
| Interface | Streamlit dashboard, one image at a time | FastAPI backend with `POST /analyze`; web front end connected to the API |
| Users and storage | None (nothing is stored) | Database, registration and login, per-user analysis history |
| Deployment | Runs locally | Docker image and a hosted demo |
| Evaluation | Experiment scripts E1 to E9 | The same experiments re-run for the new features, so results can be compared directly |
| Documents | README and docs | SRS, use-case and data-flow diagrams, test report, user manual |
| Video | Not covered | Future scope only, not part of Phase 2 |

Details and the reasoning behind the split are in [docs/phase2_roadmap.md](docs/phase2_roadmap.md).

## Ethics

Use detection results carefully. Do not use them to accuse anyone without human review. Respect dataset
licences and the privacy of people in face datasets.

## Acknowledgements

Datasets: CASIA v2.0, CoMoFoD, Columbia Splicing, FaceForensics++, 140k Real and Fake Faces (Kaggle).
Libraries: PyTorch, torchvision, OpenCV, scikit-image, scikit-learn, Streamlit, ReportLab, Matplotlib.

## License

MIT. See [LICENSE](LICENSE).