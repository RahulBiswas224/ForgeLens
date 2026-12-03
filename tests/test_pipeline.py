import numpy as np
import pytest

from forgelens.pipeline import ForgeLensPipeline


def test_classical_only_pipeline(clean_image, tmp_path):
    pipe = ForgeLensPipeline(model_path=tmp_path / "missing.pt", fusion_path=tmp_path / "none.json")
    assert not pipe.has_cnn
    res = pipe.analyze(clean_image, mode="fusion")        # asked for fusion, no CNN available
    assert res.mode == "classical"
    assert res.verdict in ("Real", "Forged")
    assert res.notes and "classical" in res.notes[0].lower()
    assert res.mask.shape == (res.original.height, res.original.width)
    assert res.heatmap is None
    assert res.scores["cnn"] is None


def test_score_image_returns_every_module(clean_image, tmp_path):
    pipe = ForgeLensPipeline(model_path=tmp_path / "missing.pt", fusion_path=tmp_path / "none.json")
    scores, timings = pipe.score_image(clean_image)
    assert {"ela", "noise", "copy_move", "classical", "cnn"} <= set(scores)
    assert all(0.0 <= scores[k] <= 1.0 for k in ("ela", "noise", "copy_move", "classical"))
    assert "ela" in timings


def test_pipeline_with_a_cnn_gives_a_heatmap(clean_image, tmp_path):
    pytest.importorskip("torch")
    from forgelens.deep.model import build_model, save_checkpoint
    ckpt = tmp_path / "tiny.pt"
    save_checkpoint(build_model("resnet18", pretrained=False), "resnet18", ckpt)

    pipe = ForgeLensPipeline(model_path=ckpt, fusion_path=tmp_path / "none.json")
    assert pipe.has_cnn
    res = pipe.analyze(clean_image, mode="fusion")
    assert res.mode == "fusion"
    assert 0.0 <= res.scores["cnn"] <= 1.0
    assert res.heatmap is not None and res.heatmap.size == res.original.size
    assert set(np.unique(res.mask)) <= {0, 255}
    assert "gradcam" in res.timings_ms
