# Phase 2 roadmap (final-year Project 3)

This repository is the Phase 1 working prototype. I plan to implement Phase 2 as my final-year Project 3.
Nothing below is built yet.

## Goal

Turn the prototype into a complete, tested and documented application, and add one new detection capability.

## Planned work

| Area | What will be added | Builds on |
|---|---|---|
| Backend API | FastAPI service with `POST /analyze`, input validation, health check | `ForgeLensPipeline` |
| Database | Users, uploads and results tables (SQLite first, PostgreSQL if needed) | `AnalysisResult` fields |
| Login and history | Registration, password hashing, token-based login, per-user history | Dashboard session state |
| AI-generated image detection | Frequency-domain features plus CNN, tested on at least two generators | `forgelens/deep/` |
| Adversarial robustness | Attack the detector (JPEG, noise, FGSM) and harden it with augmentation | `forgelens/evaluation.py` degradations |
| Better fusion | A learned combiner (for example logistic regression) in place of the single weight | `forgelens/fusion.py` |
| Deployment | Dockerfile and a hosted demo | `requirements.txt` |
| Engineering documents | SRS, use-case and data-flow diagrams, test report, user manual | `docs/` |

## Order of work

1. **Backend API and tests.** Wrap `ForgeLensPipeline` in FastAPI with input validation. This is the
   foundation for everything else.
2. **Database, login and history.** Needed for the product story and the engineering documents.
3. **AI-generated image detection.** The new detection capability.
4. **Adversarial robustness.** Attack and harden the detector, report before and after.
5. **Learned fusion.** Replace the single weight with a small trained combiner and compare it with Phase 1.
6. **Deployment and documentation.** Docker, hosted demo, SRS, diagrams, test report, user manual.

If time runs short, items 5 and the hosted demo are the first to trim. Items 1 to 4 are the core.

## Why Phase 1 is shaped this way

- All logic lives behind `ForgeLensPipeline`, so the API is a thin wrapper.
- Experiments are scripts with fixed outputs, so Phase 2 results can be compared with Phase 1 directly.
- Limitations found in Phase 1 (see `limitations.md`) become the problem statement for Phase 2.

## Out of scope for Phase 2

Real-time video deepfake detection stays future work.
