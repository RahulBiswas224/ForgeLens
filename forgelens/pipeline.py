"""The full detection pipeline: image in, verdict and evidence out."""
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from forgelens import config
from forgelens.classical.copy_move import detect_copy_move, draw_matches
from forgelens.classical.ela import ela_map, ela_mask, ela_score
from forgelens.classical.noise import noise_residual, noise_score, noise_visual
from forgelens.fusion import classical_score, fuse, load_fusion, threshold_for
from forgelens.utils import StageTimer, get_device, limit_side

log = logging.getLogger("forgelens")


@dataclass
class AnalysisResult:
    verdict: str                      # "Forged" or "Real"
    score: float                      # forgery score, 0..1
    threshold: float
    mode: str                         # the mode actually used
    scores: dict                      # per-module scores
    original: Image.Image             # image at the working size
    ela_image: Image.Image = None
    noise_image: Image.Image = None
    copy_move_image: Image.Image = None
    heatmap: Image.Image = None       # Grad-CAM overlay (CNN only)
    mask: np.ndarray = None           # uint8 0/255, same size as `original`
    timings_ms: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


class ForgeLensPipeline:
    """Loads the CNN if a checkpoint exists, otherwise runs classical-only."""

    def __init__(self, model_path=config.DEFAULT_MODEL_PATH, device=None,
                 fusion_path=config.FUSION_PATH):
        self.device = get_device(device)
        self.settings = load_fusion(fusion_path)
        self.cnn = None
        path = Path(model_path) if model_path else None
        if path is not None and path.exists():
            try:
                from forgelens.deep.model import CnnDetector
                self.cnn = CnnDetector.from_checkpoint(path, self.device)
                log.info("Loaded CNN (%s) from %s", self.cnn.arch, path)
            except Exception as exc:
                log.warning("Could not load the CNN checkpoint (%s). Running classical-only.", exc)
        else:
            log.info("No CNN checkpoint found at %s. Running classical-only.", path)

    @property
    def has_cnn(self):
        return self.cnn is not None

    # ---------- the three classical modules ----------
    def _classical(self, img, timer):
        with timer.stage("preprocess"):
            ela_src = limit_side(img, config.ELA_MAX_SIDE)
            work = limit_side(img, config.CLASSICAL_MAX_SIDE)
            work_rgb = np.asarray(work)
            gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)

        with timer.stage("ela"):
            ela_vis, ela_raw = ela_map(ela_src)
            s_ela = ela_score(ela_raw)

        with timer.stage("noise"):
            residual = noise_residual(gray)
            s_noise = noise_score(residual)
            noise_img = noise_visual(residual)

        with timer.stage("copy_move"):
            cm = detect_copy_move(gray)

        return {"work": work, "work_rgb": work_rgb, "ela_vis": ela_vis, "ela_raw": ela_raw,
                "noise_img": noise_img, "cm": cm,
                "scores": {"ela": s_ela, "noise": s_noise, "copy_move": cm.score}}

    def score_image(self, img):
        """Module scores only, no pictures. Used by the experiment scripts."""
        timer = StageTimer()
        parts = self._classical(img, timer)
        scores = dict(parts["scores"])
        scores["classical"] = classical_score(scores)
        scores["cnn"] = None
        if self.has_cnn:
            with timer.stage("cnn"):
                scores["cnn"] = self.cnn.predict(img)
        return scores, timer.ms

    # ---------- full analysis with evidence ----------
    def analyze(self, img, mode="fusion", threshold=None, heatmap=True):
        timer = StageTimer()
        notes = []
        parts = self._classical(img, timer)
        scores = dict(parts["scores"])
        scores["classical"] = classical_score(scores)
        scores["cnn"] = None

        mode_used = mode
        if mode in ("cnn", "fusion") and not self.has_cnn:
            mode_used = "classical"
            notes.append("No trained CNN found, so the result uses the classical modules only.")

        cam = None
        if self.has_cnn:
            with timer.stage("cnn"):
                scores["cnn"] = self.cnn.predict(img)
            if heatmap:
                from forgelens.deep.gradcam import GradCam
                from forgelens.deep.model import target_layer
                with timer.stage("gradcam"):
                    with GradCam(self.cnn.model, target_layer(self.cnn.model, self.cnn.arch)) as gc:
                        cam = gc.heatmap(self.cnn.tensor(img))

        with timer.stage("fusion"):
            final = fuse(scores["classical"], scores["cnn"], mode_used,
                         self.settings.get("w_classical", config.DEFAULT_CLASSICAL_WEIGHT))
            if threshold is None:
                threshold = threshold_for(self.settings, mode_used)

        with timer.stage("render"):
            work = parts["work"]
            w, h = work.size
            if cam is not None:
                from forgelens.deep.gradcam import cam_to_mask, overlay_heatmap
                heat_img = Image.fromarray(overlay_heatmap(parts["work_rgb"], cam))
                mask = cam_to_mask(cam, (w, h))
            else:
                heat_img = None
                small = cv2.resize(ela_mask(parts["ela_raw"]), (w, h), interpolation=cv2.INTER_NEAREST)
                mask = np.maximum(small, parts["cm"].mask)
            cm_img = draw_matches(parts["work_rgb"], parts["cm"])

        return AnalysisResult(
            verdict="Forged" if final >= threshold else "Real",
            score=float(final), threshold=float(threshold), mode=mode_used, scores=scores,
            original=work, ela_image=parts["ela_vis"], noise_image=parts["noise_img"],
            copy_move_image=cm_img, heatmap=heat_img, mask=mask,
            timings_ms=dict(timer.ms), notes=notes)
