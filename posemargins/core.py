"""Pose model + calibration -> people with guaranteed safety discs."""
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import Calibration

CAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibrations")
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
            (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]


@dataclass
class Person:
    box: np.ndarray          # (4,) x1, y1, x2, y2 in px
    score: float             # detection confidence
    keypoints: np.ndarray    # (17, 2) px
    conf: np.ndarray         # (17,) keypoint confidence
    radius: np.ndarray       # (17,) safety radius in px
    radius_m: np.ndarray = field(default=None)   # (17,) metres, if depth was given

    @property
    def height(self):
        return float(self.box[3] - self.box[1])

    def contains(self, point, joints=None):
        """True if `point` (x, y) lies inside any of the person's discs (optionally only `joints`)."""
        idx = range(17) if joints is None else joints
        p = np.asarray(point, np.float64)
        return any(np.linalg.norm(self.keypoints[j] - p) <= self.radius[j] for j in idx)

    def min_distance(self, point):
        """Distance (px) from `point` to the nearest disc edge; negative = inside a disc."""
        d = np.linalg.norm(self.keypoints - np.asarray(point, np.float64), axis=1) - self.radius
        return float(d.min())


def available_calibrations():
    return sorted(f[:-5] for f in os.listdir(CAL_DIR) if f.endswith(".json") and not f.startswith("watch_"))


def _cal_name(model, mode, alpha):
    stem = os.path.splitext(os.path.basename(str(model)))[0]
    return f"{stem}_{mode}_a{int(round(alpha * 100)):02d}"


class SafetyMargins:
    """Run a YOLO pose model and attach a conformal safety disc to every joint.

        sm = SafetyMargins("yolo11s-pose.pt", alpha=0.1, mode="whole-body")
        people = sm(image)                 # BGR numpy image
        vis = sm.draw(image, people)
    """

    def __init__(self, model="yolo11s-pose.pt", alpha=0.1, mode="whole-body", calibration=None,
                 det_conf=0.25, imgsz=640, device=None):
        from ultralytics import YOLO
        self.model = YOLO(model) if isinstance(model, (str, os.PathLike)) else model
        self.det_conf, self.imgsz, self.device = det_conf, imgsz, device
        if calibration is None:
            name = _cal_name(model, mode, alpha)
            path = os.path.join(CAL_DIR, name + ".json")
            if not os.path.exists(path):
                raise FileNotFoundError(f"no shipped calibration {name!r}; available: {available_calibrations()}. "
                                        "Calibrate on your own data with `posemargins calibrate`.")
            calibration = path
        self.cal = calibration if isinstance(calibration, Calibration) else Calibration.load(calibration)

    def predict_raw(self, image):
        """Boxes (P, 4), scores (P,), keypoints (P, 17, 2), keypoint confidences (P, 17)."""
        r = self.model.predict(image, conf=self.det_conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 17, 2)), np.zeros((0, 17))
        kc = r.keypoints.conf
        return (r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.xy.cpu().numpy(),
                np.ones(r.keypoints.xy.shape[:2]) if kc is None else kc.cpu().numpy())

    def __call__(self, image, depth=None, fx=None):
        """Detect people and their safety discs. With a depth map (metres, aligned) and focal length fx (px),
        each radius is also converted to metres at the joint's depth (`Person.radius_m`)."""
        boxes, scores, kpts, kconf = self.predict_raw(image)
        radius = self.cal.radius(boxes[:, 3] - boxes[:, 1], kconf) if len(boxes) else np.zeros((0, 17))
        people = [Person(boxes[i], float(scores[i]), kpts[i], kconf[i], radius[i]) for i in range(len(boxes))]
        if depth is not None:
            if fx is None:
                raise ValueError("pass fx (focal length in px) together with depth")
            for p in people:
                p.radius_m = to_metric(p.radius, p.keypoints, depth, fx)
        return people

    def draw(self, image, people, color=(60, 200, 255), thickness=2):
        return draw(image, people, color=color, thickness=thickness)


def to_metric(radius_px, keypoints, depth, fx, window=5):
    """Pinhole conversion r_m = r_px * Z / fx, with Z the median valid depth around each joint.

    This lifts the image-plane disc to a sphere slice at the joint's depth. It does not add depth error,
    so treat it as a lower bound on 3D uncertainty."""
    H, W = depth.shape[:2]
    out = np.full(len(radius_px), np.nan)
    for j, (x, y) in enumerate(np.asarray(keypoints)):
        x0, y0 = int(round(x)), int(round(y))
        if not (0 <= x0 < W and 0 <= y0 < H):
            continue
        patch = depth[max(0, y0 - window):y0 + window + 1, max(0, x0 - window):x0 + window + 1]
        z = patch[np.isfinite(patch) & (patch > 0)]
        if len(z):
            out[j] = radius_px[j] * float(np.median(z)) / fx
    return out


def draw(image, people, color=(60, 200, 255), thickness=2, alpha=0.25):
    """Translucent safety discs + skeleton."""
    out = image.copy()
    overlay = image.copy()
    for p in people:
        for j in range(17):
            if np.isfinite(p.radius[j]):
                c = tuple(int(v) for v in p.keypoints[j])
                cv2.circle(overlay, c, max(1, int(p.radius[j])), color, -1, cv2.LINE_AA)
    out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
    for p in people:
        for j in range(17):
            if np.isfinite(p.radius[j]):
                c = tuple(int(v) for v in p.keypoints[j])
                cv2.circle(out, c, max(1, int(p.radius[j])), color, 1, cv2.LINE_AA)
        for a, b in SKELETON:
            cv2.line(out, tuple(int(v) for v in p.keypoints[a]), tuple(int(v) for v in p.keypoints[b]),
                     (255, 255, 255), thickness, cv2.LINE_AA)
        for j in range(17):
            cv2.circle(out, tuple(int(v) for v in p.keypoints[j]), 3, (0, 0, 255), -1, cv2.LINE_AA)
    return out
