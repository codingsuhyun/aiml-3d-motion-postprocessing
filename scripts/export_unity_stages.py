"""
Unity 캐릭터에 입혀볼 후처리 단계별 CSV 내보내기.

data/output/unity_csv/{video}/
    1_raw.csv            후처리 없음 (MediaPipe 원본, 회전 보정만 된 추출 결과). 240fps 프레임 그대로 → 30fps로 재생하면 8배 슬로우
    2_height.csv         + 기본 제공 높이 보정(p1_2)                                       → 8배 슬로우
    3_filtered.csv       + 240Hz 필터(중앙값+Butterworth) → 8배 속도 복원(30fps) + 높이 보정   → 실제 속도
    4_footfix.csv        + 발 접지 보정(골반 이동 복원 + 발 고정, 높이 보정 대체)              → 실제 속도

먼저 scripts/p1_3_slowmo_postprocess.py 를 실행해 3, 4단계 npy를 만들어 두어야 한다.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
from p1_2_post_processing import load_raw_keypoints, create_height_corrected_target, export_unity_csv  # noqa: E402

VIDEOS = ["swing_side_1", "swing_front_1"]
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "data", "output", "unity_csv")

for v in VIDEOS:
    raw = load_raw_keypoints(os.path.join(ROOT, "data", "raw_keypoints", f"{v}.npz")).astype(float)
    stages = {
        "1_raw": raw,
        "2_height": create_height_corrected_target(raw),
        "3_filtered": np.load(os.path.join(PROC, f"{v}_B_target.npy")),
        "4_footfix": np.load(os.path.join(PROC, f"{v}_C_target.npy")),
    }
    for k, seq in stages.items():
        export_unity_csv(seq, os.path.join(OUT, v, f"{k}.csv"))
