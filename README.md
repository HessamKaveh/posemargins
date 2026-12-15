# posemargins: a guaranteed safety disc around every human joint

[![CI](https://github.com/HessamKaveh/posemargins/actions/workflows/ci.yml/badge.svg)](https://github.com/HessamKaveh/posemargins/actions/workflows/ci.yml) ![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24465847.svg)](https://doi.org/10.5281/zenodo.24465847) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HessamKaveh/posemargins/blob/main/examples/quickstart.ipynb)

**`posemargins`** wraps any YOLO11 pose model with **conformal prediction**. Every predicted joint becomes a disc that comes with a statistical guarantee: *with probability ≥ 90 %, all joints of a detected person lie inside their discs*. A robot sharing space with people can use the discs as safety margins. The repo is also a study of **when that guarantee breaks**, what it takes to repair it, and (new in 2.1) how a robot can **notice without labels** that its margins no longer hold: `CameraWatch` raises an alarm within a few frames when the camera blurs, darkens, fogs or compresses, at about 1 % false alarms.

<p align="center"><img src="results/figures/demo.gif" width="100%"></p>

*Shipped 90 % whole-body calibration for YOLO11s-pose. Right: the same frames with camera motion blur. The discs grow on their own, but the detector also loses 3 of 8 people. No margin can protect a person who is never detected (finding 4 below).*

## Quickstart

```bash
pip install "posemargins[yolo] @ git+https://github.com/HessamKaveh/posemargins"
```

```python
import cv2
from posemargins import SafetyMargins

sm = SafetyMargins("yolo11s-pose.pt", alpha=0.1, mode="whole-body")   # shipped COCO calibration
img = cv2.imread("workcell.jpg")
people = sm(img)                                    # list of Person: keypoints, conf, radius (px)

for p in people:
    if p.contains(tool_xy):                          # robot tool point inside any disc?
        robot.slow_down()
    print(p.min_distance(tool_xy))                   # px to the nearest disc edge (< 0 = inside)

cv2.imwrite("out.jpg", sm.draw(img, people))
people = sm(img, depth=depth_m, fx=fx)               # RGB-D: radius_m per joint, in metres
```

```bash
posemargins demo --source 0 --show                                  # webcam
posemargins demo --source video.mp4 --out out.mp4
posemargins list                                                    # shipped calibrations
posemargins calibrate --images my_cell/ --annotations my_cell.json \
                      --model yolo11s-pose.pt --out my_cell.json    # your camera, COCO keypoint format
```

Shipped calibrations: YOLO11 **n / s / m**-pose × **per-joint / whole-body** × **α = 0.2 / 0.1 / 0.05**, each fitted on all 5,300–5,800 detected people of COCO val2017. Calibrations are small JSON files, and `Calibration.fit(err, h, joint, conf, person)` works with any pose model that gives keypoint confidences.

### How it works

| Mode | Score | Guarantee |
|---|---|---|
| `per-joint` | Mondrian split conformal on e / h, one quantile per joint × keypoint-confidence tercile | each joint is inside its disc with prob. ≥ 1 − α (per joint type and confidence group) |
| `whole-body` | max over a person's joints of e / (h · u), where u[joint, confidence] is a scale table fitted on a disjoint half of the calibration people | **all** labelled joints of a person are inside with prob. ≥ 1 − α |

e = pixel error, h = detected box height. So a disc scales with the person's size in the image and grows when the model is unsure of a joint. Ground truth is matched to detections by box IoU (Hungarian, IoU ≥ 0.5), not by keypoint similarity, so badly posed but well detected people are kept in calibration.

---

## Part 2: an off-the-shelf detector, end to end

Part 1 (below) used ground-truth boxes. Here a YOLO11 pose model has to **find** the people itself, the way it would on a robot. All numbers are on COCO val2017: 6,352 labelled people in 2,346 images. They are means over 100 random 50/50 calibration/test splits **by image**, with 2.5–97.5 % ranges in brackets. Distances in cm assume a 170 cm person and are an illustration only.

| # | Question | Finding |
|---|---|---|
| 1 | **Does the guarantee hold on a real detector?** | **Yes, for every model and level.** Per-joint coverage is 90.0–90.1 % at 90 % and 95.0–95.1 % at 95 %. Whole-body person coverage is 90.0–90.1 % [87.9, 92.0] and 95.0–95.1 %, for YOLO11 n, s and m alike. |
| 2 | **Is "90 % per joint" safe?** | **No.** With per-joint discs, only **55 %** of people have all their joints covered (fixed radius: 58 %). Whole-body discs restore **90 %** person coverage, at a median of 30 cm instead of 11 cm (YOLO11s). |
| 3 | **Does a better model buy smaller margins?** | **Yes.** The 90 % whole-body median disc shrinks from **34 → 30 → 27 cm** going n → s → m, and the wrist disc from 42 → 30 → 27 cm. |
| 4 | **What is the biggest hole in the safety case?** | **The detector, not the keypoints.** On clean images YOLO11 n / s / m **miss 17 / 11 / 8 %** of people outright: 60 / 42 / 31 % of people under 64 px tall, and 39 / 31 / 23 % of people with < 5 labelled joints. Under heavy motion blur YOLO11s detects only **45 %** of people. In low light it detects **40 %**, and with JPEG q = 5 only **10 %**. Every guarantee here is *conditional on detection*. |
| 5 | **Does a clean calibration survive a dirty camera?** | **No.** Calibrated on clean images and deployed on blurred, dark or compressed ones, whole-body person coverage falls from 90 % to **63 / 57 / 61 %**. |
| 6 | **How much data does it take to repair?** | **About 200 labelled images.** Recalibrating on 200 images from the corrupted camera restores **90.0 / 90.5 / 90.6 %**. Even 50 images reach 91–92 % for blur and low light, but with wide ranges. This is the purpose of `posemargins calibrate`. |
| 7 | **Who is still left out?** | **Occluded joints, though the confidence bins help.** At 90 % per-joint, occluded joints get 73.5 % coverage with a fixed radius and **81.6 %** with confidence-binned discs. Whole-body discs cover 93 % of them. |

<p align="center"><img src="results/figures/yolo_recalibration.png" width="100%"></p>

<p align="center"><img src="results/figures/yolo_coverage.png" width="80%"></p>

<details><summary>Full table: YOLO11s-pose, α = 0.1 (n and m in <code>results/yolo.json</code>)</summary>

| Method | Joint coverage | Person coverage (all joints) | Median disc | Median wrist disc |
|---|---|---|---|---|
| conformal, fixed radius per joint | 89.9 % [88.7, 91.0] | 58.0 % [54.5, 60.8] | 17.9 cm | – |
| `per-joint` (confidence-binned) | 90.1 % [89.1, 91.0] | 55.2 % [52.8, 57.7] | **11.1 cm** | 16.8 cm |
| `whole-body` | 97.9 % [97.4, 98.2] | **90.0 % [87.9, 91.6]** | 30.2 cm | 30.4 cm |

| Shift (severity 3) | Detection recall | Whole-body person cov., clean calibration | … recalibrated on 200 corrupted images |
|---|---|---|---|
| none | 88.6 % | 90.0 % | – |
| motion blur | 44.8 % | 63.3 % [59.1, 67.7] | 90.0 % |
| low light | 40.0 % | 57.1 % [53.3, 62.1] | 90.5 % |
| JPEG (q = 5) | 9.7 % | 60.8 % [55.4, 66.0] | 90.6 % |

</details>

**Practical takeaway for HRC:** use **whole-body** margins, **recalibrate on ~200 images** from your own camera, and **monitor detection recall separately**. A pose-margin guarantee says nothing about the people the detector never sees.

**Limitations of part 2.** COCO photos are not a workcell camera, so the shipped calibrations are a starting point and not a certificate. The discs are 2D. `radius_m` lifts them to metres at the joint's depth but adds no depth error, so treat it as a lower bound. The guarantee is marginal over people like the calibration people, and it holds only for people who were detected.

Reproduce part 2 (~10 min on a 4 GB laptop GPU, plus ~1 min of CPU):

```bash
pip install -e ".[calibrate]" && export COCO_ROOT=/path/to/coco   # val2017/ + annotations/person_keypoints_val2017.json
python src/yolo_study.py collect && python src/yolo_study.py analyze
python src/make_demo.py /path/to/MOT17/train/MOT17-09-FRCNN/img1 results/figures/demo.gif 0 50 3
```

## Part 3: does the robot know when its margins no longer hold?

Part 2 left two holes in the safety case. The guarantee holds only for people the detector finds, and it breaks
silently when the camera degrades. Part 3 asks whether both can be closed **without labels at run time**. Data:
YOLO11s-pose on all 2,346 COCO val2017 photos with people (6,352 labelled people, 4,138 of them "near", with a
box at least 120 px tall). Each photo is seen clean and under 8 corruptions × 3 severities: the 4 of parts 1-2
and **4 kinds that nothing was designed on** (defocus, fog, overexposure, pixelate). All numbers are means over
50 random 50/50 splits by image.

<p align="center"><img src="results/figures/watch_demo.gif" width="60%"><br>
<em>Shipped 90 % discs plus a CameraWatch fitted on clean photos only. When the stream goes out of focus (a
corruption kind never used in the design), the alarm fires within two frames and names the statistic that moved.</em></p>

| # | Question | Finding |
|---|---|---|
| 8 | **How many people does a "90 %" margin really protect?** | **80 %.** Counting missed people as unprotected, the part-2 whole-body calibration protects 79.5 % [77.3, 81.2] of all people on clean photos (85.5 % of near people). |
| 9 | **Can the end-to-end guarantee be calibrated?** | **Yes.** Lower the detection threshold to 0.05 and count missed calibration people as infinite scores: **90.1 %** [88.4, 92.0] of all people and 90.2 % of near people are detected with every joint inside their discs. The price is bigger discs: ×1.56 for all people, ×1.21 for near people. |
| 10 | **Does every corruption break it?** | **Yes, even mild ones.** All 24 corrupted conditions drop end-to-end coverage below 90 % (near people). Fog level 1 is the mildest at 89.6 %; pixelation level 2 and 3 make YOLO11s detect nobody. |
| 11 | **Can a label-free monitor notice?** | **Yes, over a few frames.** `CameraWatch`, fitted on clean photos only, false-alarms on **0.9 %** of clean 10-frame windows and alarms on **85-100 %** of windows in every one of the 24 corrupted conditions, including all 12 unseen ones. Single frames are not enough: the alarm rate is 1-31 % for mild noise, fog and blur. |
| 12 | **Is every person then protected or warned about?** | **Yes, in at least 98 % of cases** with 10-frame windows (worst case: mild noise, 98.3 %). With single frames it drops to 54 %. |

<p align="center"><img src="results/figures/watch.png" width="100%"></p>

### How CameraWatch works

Eight cheap statistics per frame: six from the image (sharpness, brightness, contrast, noise level, JPEG
blockiness, saturation) and two from the detector (mean keypoint confidence and top detection score, missing when
nobody is detected). Each statistic of a new frame gets a **conformal p-value**: its rank among the clean frames.
The ranks of a window are combined per statistic (Stouffer, with a correction for the shared clean frames), and
the alarm fires when any statistic leaves a two-sided Bonferroni band. If the clean frames and the new frames are
exchangeable, the false-alarm rate is at most about the chosen level (1 %). No corrupted image is used anywhere in
fitting, so "unseen" corruptions are unseen by construction.

```python
from posemargins import CameraWatch, SafetyMargins, frame_features

sm = SafetyMargins("yolo11s-pose.pt")
def stats(img):
    people = sm(img)
    return frame_features(img, [p.score for p in people], [p.conf for p in people] or None)

watch = CameraWatch(window=10, false_alarm=0.01).fit([stats(f) for f in clean_frames])   # no labels
for frame in camera:
    if watch.update(stats(frame)) == "alarm":
        robot.slow_down()          # margins no longer certified; watch.explain(...) says why
```

```bash
posemargins watch-fit --source clean_frames/ --out watch.json           # or a clean video
posemargins demo --source 0 --watch watch.json --show                   # banner: camera OK / CAMERA ALARM
```

### What this does not show

- **Detection, not repair.** CameraWatch says *that* the margins no longer hold, not how wide they should be.
  Repair still needs labelled images from the degraded camera (part 2, finding 6).
- **It alarms on any change, not only on harmful ones.** A new scene, new lighting or a different background moves
  the same statistics. Fit it on frames from the robot's own camera and scene; the COCO fit shipped in
  `posemargins.watch.COCO_WATCH` is a demo.
- **COCO windows are random photos.** A real camera stream is a correlated video of one scene. That makes the
  statistics far steadier (good for sensitivity) but breaks the exchangeability that bounds false alarms, so measure
  the false-alarm rate on a held-out clean recording before relying on it.
- **Synthetic corruptions**, applied to whole photos at one level per window. Gradual drift (a lens slowly getting
  dirty) and corruptions that hit only part of the image were not tested.
- **End-to-end calibration counts only labelled people.** People with no labelled keypoints, and the cost of the
  extra false detections at threshold 0.05 (more discs, a slower robot), are not measured here.

Reproduce part 3 (~25 min on a 4 GB laptop GPU, plus ~25 min of CPU):

```bash
export COCO_ROOT=/path/to/coco      # val2017/ + annotations/person_keypoints_val2017.json
python src/watch_study.py collect && python src/watch_study.py analyze
python src/watch_study.py figures && python src/watch_study.py demo
```

---

## Part 1: how close can a robot get? (SimpleBaseline, ground-truth boxes)

The original study. Here the pose model is given ground-truth person boxes, which isolates keypoint uncertainty from detection errors. Its spread-based uncertainty from the heatmap allows a finer comparison of methods: heatmap Gaussian, fixed, adaptive, Mondrian and whole-body.

<p align="center"><img src="results/figures/examples.png" width="95%"></p>

*90 % safety discs from adaptive conformal prediction on an unseen COCO image. Under heavy motion blur the discs grow automatically. Red = the true joint (×) fell outside its disc.*

### Key findings (part 1)

All numbers are on COCO val2017 people the model never saw in training (6,352 people, 68,215 labelled joints, 2,346 images). Calibration and test sets are random 50/50 splits **by image**, repeated 200 times; brackets are 2.5–97.5 % ranges over repeats. Distances are converted to centimetres for a 170 cm person, for illustration only.

| # | Question | Finding |
|---|---|---|
| 1 | **Can the model's own uncertainty be trusted?** | **No, it is miscalibrated.** Reading the heatmap as a Gaussian gives **97.4 %** coverage when 90 % is asked and 89 % when 50 % is asked: much too wide at most levels, and not adjustable. |
| 2 | **Does conformal prediction deliver the promised coverage?** | **Yes, on average.** All conformal variants hit 90.0 % [89.1, 90.8] and 95.0 % exactly. The *adaptive* variant does it with a **39 % smaller median disc** than a fixed radius (9.6 vs 15.7 cm at 90 %), and 13.1 vs 29.5 cm at 95 %. |
| 3 | **"90 % per joint" ≠ "90 % of people are safe."** | With per-joint discs, **only 46–56 % of people have *all* their joints inside** their discs. A **whole-body** conformal score (max over joints) restores 90.0 % [88.3, 91.4] person-level coverage, at a median disc of 18 cm. This is the guarantee a safety controller actually needs. |
| 4 | **Who is left unprotected?** | **Occluded joints.** At 90 % overall, a fixed radius covers only **70 %** [68, 73] of occluded joints (visible: 93 %). Adaptive discs reach 75 %, and **Mondrian (confidence-grouped) conformal 84 %**. Person size and crowd size matter little (89–92 %). Coverage is flat across joints, including the **wrists**, the joints closest to a robot (90 % disc: 19.5 cm fixed → 12.9 cm adaptive → 9.3 cm Mondrian). |
| 5 | **Does the guarantee survive a dirty camera?** | **No. Every method breaks under shift, but not equally.** Calibrated on clean images and deployed on heavy motion blur, coverage collapses to **52 %** with a fixed radius, **74 %** adaptive and **86 %** Mondrian. Low light: 55 / 73 / 84 %. JPEG: 52 / 66 / 78 %. The heatmap-aware methods partly *notice* the shift and widen their discs (Mondrian median 7.6 → 36 cm under blur). A fixed radius cannot. |
| 6 | **Does calibrating on easy scenes transfer to crowds?** | **Mostly, with a small loss.** Calibrated only on people alone in their image and tested in crowds of 5+, per-joint coverage drops to 86–88 % and whole-body coverage to 84 % (target 90 %). |

**Practical takeaway for HRC:**
- Use **whole-body, uncertainty-adaptive** conformal margins rather than a fixed safety distance.
- **Recalibrate** under the robot's actual camera conditions, because a guarantee earned on clean images does not transfer to blur, low light or compression.

---


### 1.1 Setup

| | |
|---|---|
| Pose model | SimpleBaseline ResNet-50, 256×192, trained on COCO train2017 in [human-pose-estimation](https://github.com/HessamKaveh/human-pose-estimation) (68.7 AP on val2017, reproduced here exactly) |
| Boxes | ground-truth person boxes (isolates keypoint uncertainty from detection errors) |
| Data | COCO val2017: every person with ≥ 1 labelled keypoint; joints with `v = 0` (not labelled) are excluded |
| Error | Euclidean distance (px) between predicted and true joint; scale-normalised by person box height `h` where needed |
| Heatmap spread σ | second moment of the flip-averaged heatmap around its peak, minus the σ = 2 target blur, mapped to image pixels |
| Splits | 50/50 calibration/test by **image**, 200 random repeats |

### 1.2 Methods

| | Method | Score / radius | Guarantee |
|---|---|---|---|
| A | Heatmap as Gaussian | r = σ·√(−2 ln α) | none (taken at face value) |
| B | Conformal, fixed radius | score e/h per joint → r = q·h | marginal, per joint |
| C | Conformal, adaptive ("normalised") | score e/σ per joint → r = q·σ | marginal, per joint |
| D | Conformal, Mondrian | as C, separate q per joint × confidence tercile | per joint and per confidence group |
| W | Conformal, whole body | score max_j e_j/σ_j per person → r_j = q·σ_j | **all joints of a person at once** |

q is the finite-sample conformal quantile, the ⌈(n+1)(1−α)⌉-th smallest calibration score (`src/conformal.py`).

### 1.3 Results

#### Calibration (clean images)

<p align="center"><img src="results/figures/reliability.png" width="48%"></p>

| Method (α = 0.1) | Joint coverage | **Person coverage (all joints)** | Median disc | Mean disc |
|---|---|---|---|---|
| A heatmap as Gaussian | 97.4 % | 85.2 % | 16.1 cm | 23.1 cm |
| B conformal, fixed | 90.0 % | 55.7 % | 15.7 cm | 15.1 cm |
| C conformal, adaptive | 90.0 % | 49.5 % | **9.6 cm** | **13.3 cm** |
| D conformal, Mondrian | 90.0 % | 46.1 % | **7.6 cm** | 14.9 cm |
| **W conformal, whole body** | 98.1 % | **90.0 %** | 18.1 cm | 25.8 cm |

*Mean discs are capped at 2 × person height.* Mondrian has the smallest *typical* disc but a heavier tail: it spends its margin on the low-confidence joints.

#### Who is left unprotected?

<p align="center"><img src="results/figures/subgroup_coverage.png" width="90%"></p>

<p align="center"><img src="results/figures/joint_radius.png" width="80%"></p>

The face joints need discs of only 4–6 cm. Wrists, hips, knees and ankles need 12–15 cm (adaptive) or 20–25 cm (fixed). Ankles and wrists are the least precisely localised joints, and the wrists are the ones most likely to be near a robot.

#### Distribution shift: calibrated clean, deployed corrupted

<p align="center"><img src="results/figures/shift_coverage.png" width="100%"></p>

Five corruptions a workcell camera meets (motion blur, sensor noise, low light with shot noise, JPEG compression from a network stream, an object occluding 10–40 % of the person), each at 3 severities, applied to the full image before cropping. At severity 3:

| Corruption | Median error (clean 3.3 cm) | B fixed | C adaptive | D Mondrian | W whole body (person cov.) |
|---|---|---|---|---|---|
| motion blur | 12.1 cm | 51.9 % | 73.9 % | **86.2 %** | 80.9 % |
| low light | 10.8 cm | 54.9 % | 73.0 % | **84.4 %** | 76.4 % |
| JPEG (q = 5) | 12.2 cm | 52.2 % | 66.2 % | **77.8 %** | 63.9 % |
| occluder (40 %) | 7.1 cm | 66.2 % | 75.1 % | **83.2 %** | 72.6 % |
| Gaussian noise | 4.8 cm | 78.0 % | 83.0 % | **87.9 %** | 82.6 % |

All conformal guarantees assume calibration and deployment data are exchangeable, and this table shows how fast that assumption fails. The ranking B < C < D is stable across every corruption and severity: the more a method lets the model's own uncertainty shape the disc, the more of the shift it absorbs. The heatmap Gaussian (A) stays above 88 %, but only because it is over-wide everywhere.

### 1.4 Limitations

- **2D image-plane margins.** A robot needs 3D margins. The centimetre values here are an illustration (person height = 170 cm), not metric depth. The package's `depth=` option gives a first RGB-D lifting.
- **Ground-truth boxes.** Detection errors (missed or misplaced people) are not included here. Part 2 measures them with a real detector.
- **Synthetic corruptions.** They approximate, but do not replace, data from a real workcell camera.
- **Marginal guarantees.** Even Mondrian conformal prediction guarantees coverage only within the groups it conditions on (here: confidence terciles), not for every person.

### 1.5 Reproduce

```bash
pip install -r requirements.txt
export COCO_ROOT=/path/to/coco                   # val2017/ and annotations/person_keypoints_val2017.json
# model weights: train with github.com/HessamKaveh/human-pose-estimation, then
ln -s /path/to/simplebaseline_resnet50.pt cache/simplebaseline_resnet50.pt
python src/infer.py        # clean + 5 corruptions x 3 severities -> cache/outputs_*.npz  (~10 min, 4 GB GPU)
python src/analyze.py      # all experiments, results/results.json, results/figures/       (~4 min, CPU)
```

```
src/infer.py        pose inference, heatmap spread, corruptions applied before cropping
src/corruptions.py  motion blur, noise, low light, JPEG, occluder (seeded, 3 severities)
src/conformal.py    methods A, B, C, D and W
src/analyze.py      repeated image-level splits, all experiments and figures
```


## Code

```
posemargins/calibration.py   Calibration: per-joint (Mondrian) and whole-body conformal margins, save/load
posemargins/core.py          SafetyMargins (YOLO11 pose + calibration), Person, draw, to_metric (RGB-D)
posemargins/data.py          COCO-format loading, IoU matching, error collection for calibration
posemargins/corruptions.py   motion blur, noise, low light, JPEG, occluder + held-out defocus, fog, overexposure, pixelate
posemargins/watch.py         CameraWatch: label-free conformal camera monitor, frame_features
posemargins/cli.py           posemargins demo [--watch] | calibrate | watch-fit | list
src/yolo_study.py            part 2 experiments; writes the shipped calibrations
src/watch_study.py           part 3: end-to-end coverage, CameraWatch on 24 corrupted conditions
src/infer.py, src/analyze.py part 1 experiments
```

## References

- Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*, 2021.
- Papadopoulos et al., *Normalized nonconformity measures for regression conformal prediction*, 2008 (adaptive scores).
- Vovk et al., *Algorithmic Learning in a Random World*, 2005 (Mondrian conformal prediction).
- Xiao et al., *Simple Baselines for Human Pose Estimation and Tracking*, ECCV 2018.
- Jocher et al., *Ultralytics YOLO11*, 2024.
- Milan et al., *MOT16: A Benchmark for Multi-Object Tracking*, 2016 (MOT17 frames in the demo GIF, CC BY-NC-SA 3.0).
- Hendrycks & Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019.
- Bates, Candès, Lei, Romano, Sesia, *Testing for outliers with conformal p-values*, Annals of Statistics 2023 (rank-based p-values, as in CameraWatch).
- Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014 (photos in the part 3 demo GIF, CC BY 4.0 annotations; images under their Flickr licences).

## Author

Hessam Kaveh, Research Fellow, Italian Institute of Technology (IIT)

## Citation

If you use this code, please cite it (metadata in [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{kaveh2026_pose_safety_margins,
  author  = {Kaveh, Hessam},
  title   = {posemargins: conformal safety margins for human keypoints},
  year    = {2026},
  version = {2.1.0},
  doi     = {10.5281/zenodo.24465847},
  url     = {https://github.com/HessamKaveh/posemargins},
  license = {MIT}
}
```

## License

Released under the [MIT License](LICENSE).
