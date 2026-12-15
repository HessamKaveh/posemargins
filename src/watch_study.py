"""Part 3: can the robot tell when its safety margins no longer hold?

Two holes were left by part 2: the guarantee is conditional on detection, and it breaks silently when the camera
degrades. This study asks
  1. how far is the end-to-end guarantee (detected AND all joints inside the discs) from 90 %, and can it be
     calibrated to 90 % by counting missed people and lowering the detection threshold;
  2. can a label-free monitor (posemargins.CameraWatch), fitted on clean frames only, raise an alarm when a
     corruption breaks the guarantee, including corruption kinds nothing was designed on;
  3. how often is a person then either protected or covered by an alarm.

    python src/watch_study.py collect     # YOLO11s-pose on COCO val2017, clean + 8 corruptions x 3 severities
    python src/watch_study.py analyze     # repeated 50/50 image splits -> results/watch.json
    python src/watch_study.py figures     # results/figures/watch.png
    python src/watch_study.py demo        # results/figures/watch_demo.gif

COCO val2017 is expected in $COCO_ROOT (val2017/ and annotations/person_keypoints_val2017.json).
"""
import json
import os
import sys
import zlib

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from posemargins import Calibration, corruptions  # noqa: E402
from posemargins.calibration import cp_quantile  # noqa: E402
from posemargins.data import load_coco, match  # noqa: E402
from posemargins.watch import FEATURES, CameraWatch, frame_features  # noqa: E402

COCO_ROOT = os.environ.get("COCO_ROOT", os.path.expanduser("~/datasets/coco"))
CACHE = os.path.join(ROOT, "cache", "watch")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "results", "figures")
MODEL = "yolo11s-pose"
SEEN = ["motion_blur", "gaussian_noise", "low_light", "jpeg"]   # the corruptions of parts 1 and 2
HELDOUT = corruptions.HELDOUT                                     # never used before this test
CONDS = ["clean"] + [f"{c}_s{s}" for c in SEEN + HELDOUT for s in (1, 2, 3)]
ALPHA = 0.1
NEAR_PX = 120          # "near" people: ground-truth box at least 120 px tall (about a quarter of the image)
R = int(os.environ.get("REPEATS", 50))


def items():
    return load_coco(os.path.join(COCO_ROOT, "annotations", "person_keypoints_val2017.json"),
                     os.path.join(COCO_ROOT, "val2017"))


def run_collect():
    from ultralytics import YOLO
    os.makedirs(CACHE, exist_ok=True)
    its = items()
    yolo = YOLO(MODEL + ".pt")
    for cond in CONDS:
        out = os.path.join(CACHE, f"{cond}.npz")
        if os.path.exists(out):
            continue
        name, sev = (cond, 0) if cond == "clean" else (cond[:-3], int(cond[-1]))
        det_img, boxes, scores, kpts, kconf, feats = [], [], [], [], [], []
        for k, (path, _, _, meta) in enumerate(its):
            img = cv2.imread(path)
            if cond != "clean":
                img = corruptions.apply(img, name, sev, zlib.crc32(f"{meta['img_id']}-{name}-{sev}".encode()))
            r = yolo.predict(img, conf=0.05, imgsz=640, max_det=100, verbose=False)[0]
            n = 0 if r.keypoints is None else len(r.boxes)
            if n:
                det_img.append(np.full(n, k)); boxes.append(r.boxes.xyxy.cpu().numpy())
                scores.append(r.boxes.conf.cpu().numpy()); kpts.append(r.keypoints.xy.cpu().numpy())
                kconf.append(r.keypoints.conf.cpu().numpy())
            sc = r.boxes.conf.cpu().numpy() if n else None
            kc = r.keypoints.conf.cpu().numpy() if n else None
            feats.append(frame_features(img, sc, kc))
        cat = lambda x, shape: np.concatenate(x) if x else np.zeros(shape)  # noqa: E731
        np.savez_compressed(out, det_img=cat(det_img, (0,)).astype(np.int64), boxes=cat(boxes, (0, 4)),
                            scores=cat(scores, (0,)), kpts=cat(kpts, (0, 17, 2)), kconf=cat(kconf, (0, 17)),
                            feats=np.array(feats))
        print(cond, "done", flush=True)


# ---------------------------------------------------------------------------------------------- analysis
def gt_table(its):
    """One row per labelled person: image index, box, keypoints, near flag."""
    rows = []
    for k, (_, gb, gk, _) in enumerate(its):
        for i in range(len(gb)):
            rows.append((k, gb[i], gk[i]))
    img = np.array([r[0] for r in rows])
    box = np.array([r[1] for r in rows])
    kp = np.array([r[2] for r in rows])
    return img, box, kp


def person_scores(its, det, tau):
    """For every ground-truth person: matched detection (or -1) at detection threshold tau, and the arrays
    needed to fit and test a whole-body calibration."""
    keep = det["scores"] >= tau
    order = np.argsort(det["det_img"][keep], kind="stable")
    di = det["det_img"][keep][order]
    B, K, KC = det["boxes"][keep][order], det["kpts"][keep][order], det["kconf"][keep][order]
    starts = np.searchsorted(di, np.arange(len(its) + 1))
    match_det, h_det = [], []
    err_rows = []   # person index, joint, err, h, conf
    p = 0
    for k, (_, gb, gk, _) in enumerate(its):
        a, b = starts[k], starts[k + 1]
        pairs = dict(match(gb, B[a:b]))
        for i in range(len(gb)):
            if i in pairs:
                d = a + pairs[i]
                h = float(B[d, 3] - B[d, 1])
                vis = np.nonzero(gk[i, :, 2] > 0)[0]
                e = np.linalg.norm(K[d, vis] - gk[i, vis, :2], axis=1)
                err_rows.append(np.c_[np.full(len(vis), p), vis, e, np.full(len(vis), h), KC[d, vis]])
                match_det.append(d); h_det.append(h)
            else:
                match_det.append(-1); h_det.append(np.nan)
            p += 1
    E = np.concatenate(err_rows) if err_rows else np.zeros((0, 5))
    return np.array(match_det), dict(person=E[:, 0].astype(np.int64), joint=E[:, 1].astype(np.int64), err=E[:, 2],
                                     h=E[:, 3], conf=E[:, 4])


def covered(cal, J, n_people):
    """Per person: all labelled joints inside the discs (False for people without rows = missed)."""
    inside = J["err"] <= cal.radius_flat(J["h"], J["joint"], J["conf"])
    allin = np.zeros(n_people, bool)
    has = np.zeros(n_people, bool); has[J["person"]] = True
    allin[has] = True
    np.logical_and.at(allin, J["person"], inside)
    return allin


def sel(J, mask_people):
    k = mask_people[J["person"]]
    return {key: v[k] for key, v in J.items()}


def e2e_calibration(J_cal, detected_cal, alpha, seed):
    """Whole-body calibration whose quantile also counts missed people (as infinite scores).

    The scale table and the per-person scores come from Calibration.fit; missed calibration people are added
    to the conformal step in the same proportion as the people Calibration.fit holds out for it."""
    cal = Calibration.fit(J_cal["err"], J_cal["h"], J_cal["joint"], J_cal["conf"], J_cal["person"], alpha=alpha,
                          mode="whole-body", seed=seed)
    # recompute the held-out person scores exactly as fit() does
    from posemargins.calibration import _bin
    s = J_cal["err"] / J_cal["h"]
    b = _bin(J_cal["conf"], J_cal["joint"], cal.edges)
    r = s / cal.scale[J_cal["joint"], b]
    ids = np.unique(J_cal["person"])
    half = np.isin(J_cal["person"], np.random.default_rng(seed).permutation(ids)[: len(ids) // 2])
    rest = ~half
    _, inv = np.unique(J_cal["person"][rest], return_inverse=True)
    pp = np.zeros(inv.max() + 1); np.maximum.at(pp, inv, r[rest])
    n_missed = int(round((~detected_cal).sum() * len(pp) / max(detected_cal.sum(), 1)))
    q = cp_quantile(np.r_[pp, np.full(n_missed, np.inf)], alpha)
    out = Calibration("whole-body", alpha, cal.edges, q, scale=cal.scale, meta=dict(cal.meta, end_to_end=True))
    return out


def run_analyze():
    import matplotlib
    matplotlib.use("Agg")
    its = items()
    n_img = len(its)
    g_img, g_box, g_kp = gt_table(its)
    n_p = len(g_img)
    near = (g_box[:, 3] - g_box[:, 1]) >= NEAR_PX
    D = {c: dict(np.load(os.path.join(CACHE, f"{c}.npz"))) for c in CONDS}
    taus = [0.05, 0.1, 0.25]
    M = {(c, t): person_scores(its, D[c], t) for c in CONDS for t in taus}
    print("matched all conditions", flush=True)
    res = {"n_images": n_img, "n_people": int(n_p), "n_near": int(near.sum()), "near_px": NEAR_PX, "alpha": ALPHA,
           "recall": {c: {str(t): {"all": float((M[(c, t)][0] >= 0).mean()), "near": float((M[(c, t)][0][near] >= 0).mean())}
                          for t in taus} for c in CONDS}}
    rng = np.random.default_rng(0)
    acc = {}
    windows = [1, 10, 30]
    for rep in range(R):
        cal_img = rng.permutation(n_img)[: n_img // 2]
        is_cal_img = np.zeros(n_img, bool); is_cal_img[cal_img] = True
        cal_p = is_cal_img[g_img]
        for group, gmask in (("all", np.ones(n_p, bool)), ("near", near)):
            for t in taus:
                det_c, J_c = M[("clean", t)]
                Jcal = sel(J_c, cal_p & gmask)
                variants = {"conditional": Calibration.fit(Jcal["err"], Jcal["h"], Jcal["joint"], Jcal["conf"],
                                                           Jcal["person"], alpha=ALPHA, mode="whole-body", seed=rep),
                            "end-to-end": e2e_calibration(Jcal, det_c[cal_p & gmask] >= 0, ALPHA, rep)}
                for vname, cal in variants.items():
                    for c in CONDS:
                        det, J = M[(c, t)]
                        cov = covered(cal, J, n_p)
                        test = ~cal_p & gmask
                        key = (group, str(t), vname, c)
                        a = acc.setdefault(key, {"e2e": [], "cond": [], "q": []})
                        a["e2e"].append(cov[test].mean())
                        a["cond"].append(cov[test & (det >= 0)].mean() if (test & (det >= 0)).any() else np.nan)
                        a["q"].append(cal.q)
        # camera monitor: fitted on clean calibration images only, tested on windows of test images
        for w in windows:
            watch = CameraWatch(window=w, false_alarm=0.01).fit(D["clean"]["feats"][cal_img])
            test_img = np.setdiff1d(np.arange(n_img), cal_img)
            for c in CONDS:
                F = D[c]["feats"][test_img]
                alarms = [watch.check(F[rng.choice(len(F), w, replace=False)]) for _ in range(400)]
                acc.setdefault(("watch", str(w), c), []).append(np.mean(alarms))
        print("repeat", rep, flush=True)
    out = {}
    for key, v in acc.items():
        if key[0] == "watch":
            out.setdefault("watch", {}).setdefault(key[1], {})[key[2]] = {"alarm": float(np.mean(v)),
                                                                          "lo": float(np.quantile(v, 0.025)),
                                                                          "hi": float(np.quantile(v, 0.975))}
        else:
            g, t, vname, c = key
            out.setdefault("coverage", {}).setdefault(g, {}).setdefault(t, {}).setdefault(vname, {})[c] = {
                "e2e": float(np.mean(v["e2e"])), "e2e_lo": float(np.quantile(v["e2e"], 0.025)),
                "e2e_hi": float(np.quantile(v["e2e"], 0.975)), "conditional": float(np.nanmean(v["cond"])),
                "q": float(np.median(v["q"]))}
    res.update(out)
    # feature shifts: which statistic moves under which corruption (median robust z on all images)
    watch = CameraWatch(window=10).fit(D["clean"]["feats"])
    res["feature_z"] = {c: {f: float(np.nanmedian(watch.frame_z(D[c]["feats"])[:, i])) for i, f in enumerate(FEATURES)}
                        for c in CONDS}
    os.makedirs(RES, exist_ok=True)
    json.dump(res, open(os.path.join(RES, "watch.json"), "w"), indent=1)
    watch.save(os.path.join(ROOT, "posemargins", "calibrations", "watch_coco_yolo11s-pose.json"))
    print("saved results/watch.json")


BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"


def run_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = json.load(open(os.path.join(RES, "watch.json")))
    conds = [c for c in CONDS if c != "clean"]
    cov = [r["coverage"]["near"]["0.05"]["end-to-end"][c]["e2e"] for c in conds]
    w1 = [r["watch"]["1"][c]["alarm"] for c in conds]
    w10 = [r["watch"]["10"][c]["alarm"] for c in conds]
    x = np.arange(len(conds)) + np.repeat(np.arange(len(conds) // 3), 3) * 0.8
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    ax = axs[0]
    ax.bar(x, cov, 0.8, color=BLUE)
    ax.axhline(0.9, color=INK2, ls="--", lw=1.2)
    ax.text(x[-1] + 0.6, 0.9, "90 %% target\n(met on clean: %.1f %%)" % (100 * r["coverage"]["near"]["0.05"]["end-to-end"]["clean"]["e2e"]),
            fontsize=8, color=INK2, va="center")
    ax.set_ylim(0, 1); ax.set_ylabel("near people protected\n(detected and all joints inside)", fontsize=9)
    ax.set_title("end-to-end coverage, calibrated on a clean camera", loc="left", fontsize=11)
    ax = axs[1]
    ax.bar(x - 0.2, w1, 0.38, color=ORANGE, label="single frame")
    ax.bar(x + 0.2, w10, 0.38, color=BLUE, label="window of 10 frames")
    ax.axhline(r["watch"]["10"]["clean"]["alarm"], color=INK2, ls=":", lw=1.2)
    ax.set_ylim(0, 1.05); ax.set_ylabel("CameraWatch alarm rate", fontsize=9)
    ax.set_title("label-free alarm (false alarms on the clean camera: %.1f %%)" % (100 * r["watch"]["10"]["clean"]["alarm"]),
                 loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    kinds = [c[:-3] for c in conds[::3]]
    for ax in axs:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for k in range(len(kinds)):
            if kinds[k] in HELDOUT:
                ax.axvspan(x[3 * k] - 0.6, x[3 * k + 2] + 0.6, color="#f2f2f2", zorder=0)
    axs[1].set_xticks(x); axs[1].set_xticklabels(["1", "2", "3"] * len(kinds), fontsize=7)
    for k, kind in enumerate(kinds):
        axs[1].text(x[3 * k + 1], -0.3, kind.replace("_", " ") + ("\n(unseen)" if kind in HELDOUT else ""),
                    ha="center", va="top", fontsize=8, color=INK, transform=axs[1].get_xaxis_transform())
    fig.tight_layout(); fig.subplots_adjust(bottom=0.2)
    fig.savefig(os.path.join(FIG, "watch.png"), dpi=150); plt.close(fig)
    print("figure ->", os.path.join(FIG, "watch.png"))


def run_demo():
    """GIF: discs + CameraWatch banner on a stream of COCO photos that turns out of focus (an unseen kind)."""
    from PIL import Image
    from posemargins import SafetyMargins
    from posemargins.cli import _banner, _stats
    its = items()
    sm = SafetyMargins("yolo11s-pose.pt")
    D = np.load(os.path.join(CACHE, "clean.npz"))
    fit_idx = np.arange(0, len(its), 2)
    watch = CameraWatch(window=10, false_alarm=0.01).fit(D["feats"][fit_idx])
    rng = np.random.default_rng(3)
    cands = [k for k in range(1, len(its), 2) if 1 <= len(its[k][1]) <= 3
             and (its[k][1][:, 3] - its[k][1][:, 1]).max() > 200]
    pick = rng.choice(cands, 36, replace=False)
    frames = []
    for n, k in enumerate(pick):
        img = cv2.imread(its[k][0])
        sev = 0 if n < 16 else (1 if n < 24 else 2)
        if sev:
            img = corruptions.apply(img, "defocus_blur", sev, int(k))
        people = sm(img)
        vis = sm.draw(img, people)
        st = watch.update(_stats(img, people))
        why = next(iter(watch.explain(np.stack(watch._buf))), "") if st == "alarm" else ""
        vis = cv2.resize(vis, (480, int(vis.shape[0] * 480 / vis.shape[1])))
        canvas = np.full((360, 480, 3), 255, np.uint8)
        h = min(360, vis.shape[0]); canvas[:h] = vis[:h]
        canvas = _banner(canvas, st, why)
        lab = "clean camera" if sev == 0 else f"out of focus, level {sev} (never seen in design)"
        cv2.putText(canvas, lab, (8, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, lab, (8, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        frames.append(Image.fromarray(canvas[:, :, ::-1]))
    strip = Image.new("RGB", (frames[0].width, frames[0].height * 3))
    for i, f in enumerate((frames[4], frames[12], frames[-1])):
        strip.paste(f, (0, i * f.height))
    pal = strip.quantize(160)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    out = os.path.join(FIG, "watch_demo.gif")
    q[0].save(out, save_all=True, append_images=q[1:], duration=450, loop=0, optimize=True)
    print("gif ->", out, os.path.getsize(out) // 1024, "KB")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "collect":
        run_collect()
    elif cmd == "analyze":
        run_analyze()
    elif cmd == "figures":
        run_figures()
    elif cmd == "demo":
        run_demo()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
