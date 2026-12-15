"""CameraWatch: notice, without labels, when the camera no longer looks like the one the margins were calibrated on.

Safety discs from `Calibration` hold for images like the calibration images. A blurred, dark, fogged or
compressed camera breaks them (and the detector starts missing people), and nobody labels frames on a running
robot. `CameraWatch` compares cheap label-free statistics of the incoming frames with the same statistics on
clean calibration frames:

* image statistics: sharpness, brightness, contrast, noise, JPEG blockiness, saturation;
* detector statistics, when people are detected: mean keypoint confidence and top detection score.

Every statistic of a new frame gets a conformal p-value against the clean frames (its rank among them),
mapped to a normal score. Over a window of frames the scores of each statistic are summed (Stouffer), with
a variance correction for the shared calibration frames, and the alarm fires when any statistic leaves the
two-sided Bonferroni band. If the clean frames and the new frames are exchangeable (same camera, same kind of
scene) the false-alarm rate per window is at most about `false_alarm`.

    watch = CameraWatch(window=10, false_alarm=0.01).fit(clean_feature_rows)
    for frame in stream:
        status = watch.update(frame_features(frame, people))   # "ok", "alarm" or "warming up"
"""
from __future__ import annotations

import json
from collections import deque

import cv2
import numpy as np


import os

# fitted on all 2,346 clean COCO val2017 photos with people (YOLO11s-pose, window 10): a demo, not a workcell
COCO_WATCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibrations", "watch_coco_yolo11s-pose.json")

IMAGE_FEATURES = ["sharpness", "brightness", "contrast", "noise", "blockiness", "saturation"]
MODEL_FEATURES = ["kpt_conf", "det_score"]
FEATURES = IMAGE_FEATURES + MODEL_FEATURES


def image_features(img: np.ndarray) -> np.ndarray:
    """Label-free statistics of a BGR uint8 image, computed at 320 px width."""
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("expected a BGR image of shape (H, W, 3)")
    h, w = img.shape[:2]
    small = cv2.resize(img, (320, max(8, int(round(h * 320 / w)))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sharp = np.log(cv2.Laplacian(g, cv2.CV_32F).var() + 1e-3)
    # Immerkaer's noise estimate: residual of a Laplacian-difference kernel, robust to edges via the median
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    noise = np.log(np.median(np.abs(cv2.filter2D(g, -1, k))) + 1e-3)
    # blockiness on the full-resolution image: gradient energy on the 8-px JPEG grid vs elsewhere
    G = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dx = np.abs(np.diff(G, axis=1)).mean(0)
    on = dx[7::8].mean() if len(dx) > 16 else 0.0
    off = np.delete(dx, np.s_[7::8]).mean() if len(dx) > 16 else 1.0
    block = np.log((on + 1e-3) / (off + 1e-3))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    return np.array([sharp, g.mean() / 255.0, g.std() / 255.0, noise, block, hsv[..., 1].mean() / 255.0])


def model_features(scores=None, kconf=None, min_score: float = 0.25) -> np.ndarray:
    """Detector statistics of one frame: mean keypoint confidence of confident detections and top detection
    score. NaN when there is no detection (a frame without people says nothing about the detector)."""
    scores = np.zeros(0) if scores is None else np.asarray(scores, np.float64)
    if len(scores) == 0:
        return np.array([np.nan, np.nan])
    keep = scores >= min_score
    kc = np.nan
    if kconf is not None and keep.any():
        kc = float(np.asarray(kconf, np.float64)[keep].mean())
    return np.array([kc, float(scores.max())])


def frame_features(img: np.ndarray, scores=None, kconf=None) -> np.ndarray:
    """All CameraWatch statistics of one frame (image + detector)."""
    return np.r_[image_features(img), model_features(scores, kconf)]


class CameraWatch:
    def __init__(self, window: int = 10, false_alarm: float = 0.01, features=None):
        if window < 1:
            raise ValueError("window must be >= 1")
        if not 0 < false_alarm < 1:
            raise ValueError("false_alarm must be in (0, 1)")
        self.window, self.false_alarm = int(window), float(false_alarm)
        self.features = list(features or FEATURES)
        self.idx = [FEATURES.index(f) for f in self.features]
        self.ref: list | None = None          # sorted clean values of every statistic
        self._buf: deque = deque(maxlen=self.window)

    @property
    def threshold(self) -> float:
        from statistics import NormalDist
        return NormalDist().inv_cdf(1 - self.false_alarm / (2 * len(self.features)))

    # ------------------------------------------------------------------ fitting
    def fit(self, F_clean) -> "CameraWatch":
        """Fit on feature rows of clean frames (rows = frames, columns = FEATURES). Needs no labels."""
        F = np.asarray(F_clean, np.float64)
        if F.ndim != 2 or F.shape[1] != len(FEATURES):
            raise ValueError(f"expected rows of {len(FEATURES)} features")
        if len(F) < 20:
            raise ValueError("need at least 20 clean frames")
        self.ref = []
        for i in self.idx:
            v = F[:, i]
            self.ref.append(np.sort(v[np.isfinite(v)]))
        return self

    # ------------------------------------------------------------------ scores
    def frame_z(self, F) -> np.ndarray:
        """Normal scores of every statistic of every frame: Phi^-1 of its conformal rank among clean frames."""
        from scipy.stats import norm
        if self.ref is None:
            raise RuntimeError("call fit() first")
        F = np.atleast_2d(np.asarray(F, np.float64))[:, self.idx]
        Z = np.full(F.shape, np.nan)
        for k, ref in enumerate(self.ref):
            x = F[:, k]
            ok = np.isfinite(x)
            if not ok.any() or len(ref) == 0:
                continue
            lo = np.searchsorted(ref, x[ok], side="left")
            hi = np.searchsorted(ref, x[ok], side="right")
            u = (lo + hi + 1) / (2.0 * (len(ref) + 1))          # mid-rank, strictly inside (0, 1)
            Z[ok, k] = norm.ppf(u)
        return Z

    def window_z(self, F_window) -> np.ndarray:
        """Window score of every statistic (about N(0, 1) on a clean camera)."""
        Z = self.frame_z(F_window)
        n = np.sum(np.isfinite(Z), axis=0)
        n_ref = np.array([len(r) for r in self.ref], np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.nansum(Z, axis=0) / np.sqrt(n * (1 + n / n_ref))
        return np.where(n > 0, out, np.nan)

    def window_score(self, F_window) -> float:
        z = self.window_z(F_window)
        z = z[np.isfinite(z)]
        return float(np.abs(z).max()) if len(z) else 0.0

    # ------------------------------------------------------------------ run time
    def check(self, F_window) -> bool:
        """True (alarm) if this window of frames does not look like the clean camera."""
        return self.window_score(F_window) > self.threshold

    def update(self, features) -> str:
        """Stream one frame's features; returns 'warming up', 'ok' or 'alarm'."""
        self._buf.append(np.asarray(features, np.float64))
        if len(self._buf) < self.window:
            return "warming up"
        return "alarm" if self.check(np.stack(self._buf)) else "ok"

    def explain(self, F_window) -> dict:
        """Window score of every statistic, largest first (which statistic raised the alarm)."""
        out = {f: float(v) for f, v in zip(self.features, self.window_z(F_window)) if np.isfinite(v)}
        return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return dict(window=self.window, false_alarm=self.false_alarm, features=self.features,
                    ref=[r.tolist() for r in self.ref])

    @classmethod
    def from_dict(cls, d: dict) -> "CameraWatch":
        w = cls(window=d["window"], false_alarm=d["false_alarm"], features=d["features"])
        w.ref = [np.asarray(r, np.float64) for r in d["ref"]]
        return w

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path: str) -> "CameraWatch":
        with open(path) as f:
            return cls.from_dict(json.load(f))
