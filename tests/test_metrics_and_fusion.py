import numpy as np

from forgelens import fusion
from forgelens.metrics import best_threshold, binary_metrics, mask_iou_dice


def test_perfect_scores_give_perfect_metrics():
    m = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
    assert m["f1"] == 1.0 and m["auc"] == 1.0 and (m["tp"], m["tn"], m["fp"], m["fn"]) == (2, 2, 0, 0)


def test_best_threshold_ignores_the_call_everything_forged_cutoff():
    y = [0, 0, 0, 1, 1]
    score = [0.0, 0.0, 0.0, 0.6, 0.7]            # mostly zeros, like the copy-move score
    t, f1 = best_threshold(y, score)
    assert t > 0.0 and f1 == 1.0


def test_mask_overlap():
    a = np.zeros((10, 10), np.uint8); a[:5] = 255
    b = np.zeros((10, 10), np.uint8); b[:5, :5] = 255
    iou, dice = mask_iou_dice(a, b)
    assert abs(iou - 0.5) < 1e-6 and abs(dice - 2 / 3) < 1e-6


def test_fuse_modes():
    assert fusion.fuse(0.2, 0.8, "classical") == 0.2
    assert fusion.fuse(0.2, 0.8, "cnn") == 0.8
    assert abs(fusion.fuse(0.2, 0.8, "fusion", w=0.5) - 0.5) < 1e-9
    assert fusion.fuse(0.3, None, "fusion") == 0.3          # no CNN, falls back to classical


def test_classical_score_skips_missing_values():
    assert abs(fusion.classical_score({"ela": 0.2, "noise": None, "copy_move": 0.4}) - 0.3) < 1e-9


def test_tune_and_save_roundtrip(tmp_path):
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    classical = np.array([0.1, 0.2, 0.1, 0.3, 0.6, 0.7, 0.5, 0.8])
    cnn = np.array([0.2, 0.1, 0.3, 0.2, 0.9, 0.8, 0.7, 0.9])
    settings = fusion.tune(y, classical, cnn)
    assert 0.0 <= settings["w_classical"] <= 1.0
    assert {"fusion", "classical", "cnn"} <= set(settings["thresholds"])
    path = tmp_path / "fusion.json"
    fusion.save_fusion(settings, path)
    assert fusion.load_fusion(path)["w_classical"] == settings["w_classical"]


def test_load_fusion_defaults_when_file_missing(tmp_path):
    assert "w_classical" in fusion.load_fusion(tmp_path / "nope.json")
