"""Command line: `posemargins demo | calibrate | watch-fit | list`."""
import argparse
import os
import sys

import cv2
import numpy as np


def _frames(source, limit=None):
    """Frames from an image folder, a video file or a webcam index."""
    if os.path.isdir(source):
        names = sorted(f for f in os.listdir(source) if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        for k, f in enumerate(names):
            if limit and k >= limit:
                return
            yield cv2.imread(os.path.join(source, f))
        return
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    k = 0
    while not limit or k < limit:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
        k += 1
    cap.release()


def _stats(frame, people):
    from .watch import frame_features
    if not people:
        return frame_features(frame)
    return frame_features(frame, np.array([p.score for p in people]), np.stack([p.conf for p in people]))


def _banner(vis, status, why=""):
    col = {"ok": (60, 170, 60), "alarm": (40, 40, 230)}.get(status, (120, 120, 120))
    text = {"ok": "camera OK", "alarm": f"CAMERA ALARM: margins not valid ({why})"}.get(status, "camera: warming up")
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), col, -1)
    cv2.putText(vis, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def watch_fit(a):
    from .core import SafetyMargins
    from .watch import CameraWatch
    sm = SafetyMargins(a.model, device=a.device)
    F = np.stack([_stats(f, sm(f)) for f in _frames(a.source, a.max_frames)])
    w = CameraWatch(window=a.window, false_alarm=a.false_alarm).fit(F)
    w.save(a.out)
    print(f"fitted on {len(F)} clean frames (window {a.window}, false alarms ~{a.false_alarm:.0%}) -> {a.out}")


def demo(a):
    from .core import SafetyMargins
    sm = SafetyMargins(a.model, alpha=a.alpha, mode=a.mode, calibration=a.calibration, device=a.device)
    watch = None
    if a.watch:
        from .watch import CameraWatch
        watch = CameraWatch.load(a.watch)
    src = int(a.source) if a.source.isdigit() else a.source
    if isinstance(src, str) and os.path.splitext(src)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        img = cv2.imread(src)
        people = sm(img)
        out = sm.draw(img, people)
        if watch is not None and watch.window == 1:
            st = watch.update(_stats(img, people))
            out = _banner(out, st, next(iter(watch.explain(np.stack(watch._buf))), "") if st == "alarm" else "")
        cv2.imwrite(a.out or "posemargins_out.jpg", out)
        print("wrote", a.out or "posemargins_out.jpg")
        return
    cap = cv2.VideoCapture(src)
    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        people = sm(frame)
        vis = sm.draw(frame, people)
        if watch is not None:
            st = watch.update(_stats(frame, people))
            why = next(iter(watch.explain(np.stack(watch._buf))), "") if st == "alarm" else ""
            vis = _banner(vis, st, why)
        if a.out:
            if writer is None:
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, vis.shape[1::-1])
            writer.write(vis)
        if a.show:
            cv2.imshow("posemargins", vis)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    cap.release()
    if writer is not None:
        writer.release()
        print("wrote", a.out)


def calibrate(a):
    from .calibration import Calibration
    from .core import SafetyMargins
    from .data import collect, load_coco
    sm = SafetyMargins.__new__(SafetyMargins)
    from ultralytics import YOLO
    sm.model, sm.det_conf, sm.imgsz, sm.device = YOLO(a.model), a.det_conf, 640, a.device
    d = collect(sm.predict_raw, load_coco(a.annotations, a.images))
    cal = Calibration.fit(d["err"], d["h"], d["joint"], d["conf"], d["person"], alpha=a.alpha, mode=a.mode,
                          meta=dict(model=os.path.basename(a.model), data=os.path.basename(a.annotations)))
    cal.save(a.out)
    print(f"{len(np.unique(d['person']))} people, {len(d['err'])} joints, detection recall "
          f"{d['gt_detected'].mean():.1%} -> {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="posemargins", description="Conformal safety margins for human keypoints")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("demo", "calibrate"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="yolo11s-pose.pt")
        p.add_argument("--alpha", type=float, default=0.1, help="miss rate: 0.1 = 90 %% guarantee")
        p.add_argument("--mode", default="whole-body", choices=["whole-body", "per-joint"])
        p.add_argument("--device", default=None)
        if name == "demo":
            p.add_argument("--source", required=True, help="image, video file or webcam index")
            p.add_argument("--out", default=None)
            p.add_argument("--show", action="store_true")
            p.add_argument("--calibration", default=None, help="your own calibration .json")
            p.add_argument("--watch", default=None, help="CameraWatch .json from `posemargins watch-fit`")
        else:
            p.add_argument("--images", required=True, help="image folder")
            p.add_argument("--annotations", required=True, help="COCO-format person keypoint json")
            p.add_argument("--out", required=True)
            p.add_argument("--det-conf", type=float, default=0.25)
    p = sub.add_parser("watch-fit", help="fit the label-free camera monitor on clean frames")
    p.add_argument("--source", required=True, help="folder of clean images, a clean video or a webcam index")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="yolo11s-pose.pt")
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--false-alarm", type=float, default=0.01)
    p.add_argument("--max-frames", type=int, default=2000)
    p.add_argument("--device", default=None)
    sub.add_parser("list")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        from .core import available_calibrations
        print("\n".join(available_calibrations()))
    else:
        {"demo": demo, "calibrate": calibrate, "watch-fit": watch_fit}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
