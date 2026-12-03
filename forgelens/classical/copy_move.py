"""Copy-move detection with ORB keypoints.

Copy-move means a region was copied and pasted somewhere else in the same
picture (for example to hide an object or duplicate a crowd). We look for
keypoints inside the image that match other keypoints in the same image,
then check with RANSAC that the matches agree on one consistent shift.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image


@dataclass
class CopyMoveResult:
    score: float = 0.0
    inliers: int = 0
    pairs: list = field(default_factory=list)   # [((x1, y1), (x2, y2)), ...]
    mask: np.ndarray = None                      # uint8 mask (0 or 255), same size as the input


def detect_copy_move(gray, min_dist=40, ratio=0.75, min_matches=8, ransac_thresh=3.0,
                     max_features=3000):
    """Look for a duplicated region in a grey (uint8) image."""
    h, w = gray.shape
    result = CopyMoveResult(mask=np.zeros((h, w), dtype=np.uint8))

    orb = cv2.ORB_create(nfeatures=max_features)
    keypoints, des = orb.detectAndCompute(gray, None)
    if des is None or len(keypoints) < 10:
        return result

    # Match the image against itself. Neighbour 0 is the keypoint itself
    # (distance 0), so the real candidates are neighbours 1 and 2.
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = matcher.knnMatch(des, des, k=3)

    seen = set()
    pairs = []
    for m in knn:
        if len(m) < 3:
            continue
        best, second = m[1], m[2]
        if best.distance >= ratio * second.distance:
            continue                                  # ambiguous match, skip
        p1 = keypoints[best.queryIdx].pt
        p2 = keypoints[best.trainIdx].pt
        if np.hypot(p1[0] - p2[0], p1[1] - p2[1]) < min_dist:
            continue                                  # too close, probably the same texture patch
        key = tuple(sorted([(round(p1[0]), round(p1[1])), (round(p2[0]), round(p2[1]))]))
        if key in seen:                               # A->B and B->A are the same pair
            continue
        seen.add(key)
        pairs.append((p1, p2))

    if len(pairs) < min_matches:
        return result

    src = np.float32([p[0] for p in pairs])
    dst = np.float32([p[1] for p in pairs])
    matrix, inlier_flags = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh)
    if matrix is None or inlier_flags is None:
        return result

    keep = inlier_flags.ravel().astype(bool)
    good = [p for p, ok in zip(pairs, keep) if ok]
    if len(good) < min_matches:
        return result

    result.inliers = len(good)
    result.pairs = good
    result.score = float(min(len(good) / 25.0, 1.0))   # 25 verified matches counts as "certain"

    # Mask: a blob around every verified point, joined up a little.
    for (p1, p2) in good:
        for (x, y) in (p1, p2):
            cv2.circle(result.mask, (int(x), int(y)), 14, 255, -1)
    result.mask = cv2.morphologyEx(result.mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return result


def draw_matches(rgb, result):
    """Draw the verified matches on a copy of the image. rgb: uint8 (H, W, 3)."""
    canvas = np.ascontiguousarray(rgb.copy())
    for (p1, p2) in result.pairs:
        a = (int(p1[0]), int(p1[1]))
        b = (int(p2[0]), int(p2[1]))
        cv2.line(canvas, a, b, (255, 220, 0), 1, cv2.LINE_AA)
        cv2.circle(canvas, a, 3, (255, 60, 60), -1)
        cv2.circle(canvas, b, 3, (60, 160, 255), -1)
    return Image.fromarray(canvas)
