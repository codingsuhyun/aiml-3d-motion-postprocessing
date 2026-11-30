# 3D Motion Data Post-Processing — Badminton Swing (240fps slow motion)

Assignment 02: extract 3D motion from video, find the problems, post-process it, and compare before/after.
Data: a self-recorded badminton swing, front and side views, shot at 240fps slow motion (8× slower than real time).

## Pipeline

| Step | What it does | Where |
|---|---|---|
| 0. Rotation fix *(added)* | Reads the phone video's 90° rotation tag and rotates frames upright before pose extraction | `scripts/p1_create_raw_keypoints.py` |
| 1. 240Hz filter *(added)* | Median filter (7 frames) + 4th-order 8Hz zero-phase Butterworth, applied on the dense 240fps data | `scripts/p1_3_slowmo_postprocess.py` |
| 2. Speed restore *(added)* | Keeps 1 of every 8 frames → real speed at 30fps | `scripts/p1_3_slowmo_postprocess.py` |
| 3. Height correction *(provided)* | Puts the lowest foot on the floor (y=0) every frame | `scripts/p1_2_post_processing.py` |
| 4. Foot-contact fix *(added, replaces 3)* | Detects planted feet → recovers hip (root) motion → locks feet on the floor | `scripts/foot_contact.py` |

Compared versions (all final results at real speed, 30fps):

- **A**: speed restore only (no filter)
- **A'**: speed restore → same filter at 30fps (like a normal-speed video)
- **B**: filter at 240Hz → speed restore (proposed)
- **C**: B + foot-contact fix

## Files

```
scripts/
  p1_create_raw_keypoints.py   MediaPipe BlazePose 3D keypoint extraction (+ rotation fix)
  p1_2_post_processing.py      provided post-processing (height correction, Unity CSV export)
  p1_3_slowmo_postprocess.py   main experiment: builds A / A' / B / C, metrics, comparison plots
  foot_contact.py              foot-contact detection, root recovery, foot locking
  view_raw.py                  3D viewer (viser) to play raw / processed motions side by side
  export_unity_stages.py       per-stage CSVs for applying the motion to a Unity character
  make_report_figures.py       figures used in the report
utils/viser_test.py            skeleton connections / viewer helper (provided)
data/raw_keypoints/            extracted keypoints (swing_front_1, swing_side_1)
data/output/metrics.csv        comparison metrics for A / A' / B / C
data/output/figures/           comparison plots
data/output/unity_csv/         Unity CSVs per processing stage (see below)
```

The raw videos are not included (the person in them is identifiable). To re-extract, put
`swing_front_1.mp4` / `swing_side_1.mp4` in `data/raw_videos/`.

## How to run

```bash
conda env create -f environment.yml
conda activate ai_ml_final

# (optional) re-extract keypoints from the videos (one process per video)
python scripts/p1_create_raw_keypoints.py data/raw_videos/swing_front_1.mp4 data/raw_videos/swing_side_1.mp4

python scripts/p1_3_slowmo_postprocess.py      # A / A' / B / C + metrics.csv + plots
python scripts/export_unity_stages.py          # Unity CSVs per stage
python scripts/view_raw.py swing_side_1_B swing_side_1_C   # open http://localhost:8080
python scripts/make_report_figures.py          # report figures (FIG_LANG=en for English labels)
```

## Results

| Metric (front / side) | A | A' | B |
|---|---|---|---|
| Wrist error vs. sampled frame (cm) ↓ | 5.72 / 1.11 | 4.50 / 0.82 | **0.08 / 0.02** |
| Mean jerk (m/s³) ↓ | 4222 / 1926 | 1057 / 521 | 1392 / 615 |
| Peak wrist speed (m/s) | 24.5 (spike) / 12.4 | 11.7 / 9.5 | 12.6 / 10.1 |

- Speeding up alone (A) keeps the spikes and jitter.
- Filtering at 30fps (A') is smooth but also blurs the swing (lower peak speed).
- Filtering at 240Hz first (B) is stable no matter which frames are sampled. B's near-zero error is partly by construction (it filters before sampling).

Foot slide while planted (B → C): front left foot **186 → 2 cm**, side left foot 156 → 11 cm, side right foot 80 → 21 cm.
Bone lengths and wrist speed are almost unchanged.

## Unity CSVs (`data/output/unity_csv/{video}/`)

| File | Processing | Playback at 30fps |
|---|---|---|
| `1_raw.csv` | none (rotation-fixed extraction, hip = origin) | 8× slow |
| `2_height.csv` | + provided height correction | 8× slow |
| `3_filtered.csv` | + 240Hz filter → speed restore → height correction (= B) | real speed |
| `4_footfix.csv` | + foot-contact fix: root motion recovery + foot lock (= C) | real speed |

`4_footfix` moves the whole body (root motion). If the character stays in place in Unity, the script is ignoring the hip position.

## Limitations

- Multi-frame misdetections (front, around 1.6 s) survive filtering.
- C's small slide value partly comes from the foot lock itself. Locking also changes shin length slightly, so IK is needed.
- The front and side clips were recorded one after another, not simultaneously, so they were not fused into one motion.
