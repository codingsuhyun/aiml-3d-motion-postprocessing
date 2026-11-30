"""
후처리 전(raw) 모션을 viser로 재생한다.

사용법 (final_project 폴더에서):
    python scripts/view_raw.py                              # 정면 + 측면 나란히
    python scripts/view_raw.py swing_side_1                 # 하나만
    python scripts/view_raw.py swing_front_1 swing_side_1   # 여러 개 나란히
    python scripts/view_raw.py swing_front_1_A swing_front_1_B   # 후처리 결과(processed/*_target.npy) 비교

- raw 그대로 재생한다. 단, world 좌표는 골반이 원점(y=0)이라 발이 바닥 아래에 있으므로
  '시퀀스 전체에서 가장 낮은 발 높이' 하나만큼 위로 올려서 그리드 위에 세운다.
  (상수 하나를 더하는 것뿐이라 떨림·튐 같은 문제는 그대로 보인다)
- 브라우저에서 http://localhost:8080 열기. 종료는 Ctrl+C.
- 화면 오른쪽 GUI에서 일시정지 / 프레임 이동 / 속도 조절 가능.
"""
import os
import sys
import time

import numpy as np
import viser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.viser_test import POSE_CONNECTIONS  # noqa: E402

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
FPS = 30
OFFSET_X = 1.5  # 스켈레톤 사이 간격(m)
COLORS = [(1.0, 0.5, 0.2), (0.3, 0.8, 1.0), (0.5, 1.0, 0.3), (1.0, 0.4, 0.8)]


def load_raw(name):
    data = np.load(os.path.join(RAW_KEYPOINTS_DIR, f"{name}.npz"), allow_pickle=True)["data"]
    data = data.astype(float)
    T = len(np.unique(data[:, 0]))
    seq = data[:, 2:5].reshape(T, 33, 3)
    vis = data[:, 5].reshape(T, 33)
    return seq, vis


def load_any(name):
    """raw_keypoints/{name}.npz 가 있으면 raw, 없으면 processed/{name}_target.npy (후처리 결과)."""
    if os.path.exists(os.path.join(RAW_KEYPOINTS_DIR, f"{name}.npz")):
        seq, _ = load_raw(name)
        seq = seq.copy()
        seq[:, :, 1] -= np.minimum(seq[:, 31, 1], seq[:, 32, 1]).min()  # 전체에서 한 번만 바닥 맞춤
        return seq
    return np.load(os.path.join(PROCESSED_DIR, f"{name}_target.npy")).copy()


def main():
    names = sys.argv[1:] or ["swing_front_1", "swing_side_1"]
    seqs = []
    for i, name in enumerate(names):
        seq = load_any(name)
        seq[:, :, 0] += (i - (len(names) - 1) / 2) * OFFSET_X
        seqs.append(seq)
        print(f"{name}: {len(seq)} frames")

    server = viser.ViserServer(port=8080)
    server.scene.set_up_direction("+y")  # 데이터는 y가 위쪽 (viser 기본값은 +z)
    print("Open browser -> http://localhost:8080  (Ctrl+C to stop)")

    # 바닥 그리드
    g = np.arange(-2.0, 2.01, 0.2)
    grid = np.concatenate([[[[x, 0, -2], [x, 0, 2]] for x in g], [[[-2, 0, z], [2, 0, z]] for z in g]])
    server.scene.add_line_segments("/grid", points=grid, colors=(0.8, 0.8, 0.8), line_width=1.0)

    handles = []
    for i, (name, seq) in enumerate(zip(names, seqs)):
        # 후처리 버전은 그래프와 같은 색 (A 주황, A' 청록, B 파랑)
        suffix_color = {"_A": (0.92, 0.41, 0.20), "_A2": (0.11, 0.69, 0.48), "_B": (0.16, 0.47, 0.84),
                        "_C": (0.93, 0.63, 0.0)}
        c = next((v for s, v in suffix_color.items() if name.endswith(s)), COLORS[i % len(COLORS)])
        pts = server.scene.add_point_cloud(f"/{name}/pts", points=seq[0], colors=c, point_size=0.03)
        lines = server.scene.add_line_segments(
            f"/{name}/lines", points=seq[0][np.array(POSE_CONNECTIONS)], colors=c, line_width=3.0)
        server.scene.add_label(f"/{name}/label", text=name, position=(seq[0, 0, 0], 2.0, 0.0))
        handles.append((pts, lines))

    T_max = max(len(s) for s in seqs)
    playing = server.gui.add_checkbox("Playing", initial_value=True)
    frame = server.gui.add_slider("Frame", min=0, max=T_max - 1, step=1, initial_value=0)
    speed = server.gui.add_slider("Speed", min=0.1, max=2.0, step=0.1, initial_value=1.0)

    def draw(t):
        for (pts, lines), seq in zip(handles, seqs):
            p = seq[min(t, len(seq) - 1)]
            pts.points = p
            lines.points = p[np.array(POSE_CONNECTIONS)]

    frame.on_update(lambda _: draw(int(frame.value)))

    try:
        while True:
            if playing.value:
                frame.value = (int(frame.value) + 1) % T_max
            time.sleep(1 / (FPS * speed.value))
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
