"""
슬로우모션(240fps 촬영 → 30fps 재생, 8배 느림) 영상의 모션 데이터 후처리 실험.

아이디어
    슬로우모션은 실제 1초에 240개의 관측값이 있다.
    떨림(노이즈)은 프레임마다 독립적으로 생기고, 실제 동작은 프레임 사이에 연속적이다.
    → 촘촘한(240Hz) 데이터에서 먼저 노이즈를 거르고, 그다음 실제 속도(30fps)로 줄이면
      일반 속도 영상보다 깨끗한 모션이 된다.

비교하는 세 가지 (모두 최종 결과는 '실제 속도 30fps')
    A  : raw → 8프레임마다 1개만 남김 (필터 없이 속도만 올림)
    A' : raw → 8프레임마다 1개만 남김 → 30fps에서 같은 필터 적용 (일반 영상에서 필터링하는 경우)
    B  : raw → 240Hz에서 필터 적용 → 8프레임마다 1개만 남김 (제안 방법)
    그 다음 세 결과 모두 기본 제공 후처리(높이 보정)를 적용해 Unity CSV로 내보낸다.

필터 = (1) 중앙값 필터: 한두 프레임만 튀는 값 제거
       (2) Butterworth 저역통과 필터(양방향, 위상 지연 없음): 고주파 떨림 제거

사용법 (final_project 폴더에서):
    python scripts/p1_3_slowmo_postprocess.py
결과:
    data/processed/{name}_{A|A2|B}_target.npy / .csv
    data/output/figures/*.png
    data/output/metrics.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, medfilt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from p1_2_post_processing import create_height_corrected_target, export_unity_csv  # noqa: E402
from foot_contact import fix_foot_sliding, foot_slide_metrics, sole  # noqa: E402

RAW_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "data", "output", "figures")
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------- 파라미터 (바꿔가며 실험해 보세요) ----------------
VIDEOS = ["swing_front_1", "swing_side_1"]
CAPTURE_FPS = 240          # 실제 촬영 fps
OUT_FPS = 30               # 최종(실제 속도) fps
SLOW = CAPTURE_FPS // OUT_FPS  # 8
CUTOFF_HZ = 8.0            # 저역통과 차단 주파수 (실제 시간 기준 Hz)
FILTER_ORDER = 4
MEDIAN_SEC = 0.03          # 중앙값 필터 창 길이 (실제 시간 기준 초)

# BlazePose 관절 번호
R_SHOULDER, R_ELBOW, R_WRIST = 12, 14, 16
L_SHOULDER, L_ELBOW, L_WRIST = 11, 13, 15
BONES = {  # 실제로는 길이가 변하지 않아야 하는 뼈
    "R_upperarm": (R_SHOULDER, R_ELBOW), "R_forearm": (R_ELBOW, R_WRIST),
    "L_upperarm": (L_SHOULDER, L_ELBOW), "L_forearm": (L_ELBOW, L_WRIST),
    "R_thigh": (24, 26), "R_shin": (26, 28), "L_thigh": (23, 25), "L_shin": (25, 27),
}

# 색: dataviz 기본 팔레트 슬롯 순서 (1 blue, 2 orange, 3 aqua), raw는 중립 회색
COLOR = {"B": "#2a78d6", "A": "#eb6834", "A2": "#1baf7a", "C": "#eda100", "raw": "#b5b3ad"}
LABEL = {"A": "A: speed-up only", "A2": "A': speed-up → filter (30fps)",
         "B": "B: filter (240Hz) → speed-up", "C": "C: B + foot-contact fix"}


def load_raw(name):
    data = np.load(os.path.join(RAW_DIR, f"{name}.npz"), allow_pickle=True)["data"].astype(float)
    frames = np.unique(data[:, 0]).astype(int)
    assert len(frames) == frames.max() + 1, "누락 프레임이 있음 → 보간 먼저 필요"
    return data[:, 2:5].reshape(len(frames), 33, 3)


def smooth(seq, fps):
    """seq (T,33,3)를 시간축으로 필터링. fps = 이 데이터의 '실제 시간' 샘플링 레이트."""
    k = max(3, int(round(MEDIAN_SEC * fps)) | 1)  # 홀수, 최소 3
    out = medfilt(seq, kernel_size=(k, 1, 1))
    b, a = butter(FILTER_ORDER, CUTOFF_HZ / (fps / 2), btype="low")
    return filtfilt(b, a, out, axis=0)


def make_versions(raw):
    A = raw[::SLOW]
    return {
        "A": A,
        "A2": smooth(A, OUT_FPS),
        "B": smooth(raw, CAPTURE_FPS)[::SLOW],
    }


def metrics(seq, fps):
    """정답이 없으므로 '물리적으로 당연한 것'을 기준으로 품질을 잰다."""
    vel = np.diff(seq, axis=0) * fps                 # m/s
    acc = np.diff(seq, n=2, axis=0) * fps ** 2       # m/s^2
    jerk = np.diff(seq, n=3, axis=0) * fps ** 3      # m/s^3
    bone_cv = np.mean([np.std(L) / np.mean(L) * 100 for L in
                       (np.linalg.norm(seq[:, a] - seq[:, b], axis=1) for a, b in BONES.values())])
    speed = np.linalg.norm(vel, axis=2)
    return {
        "bone_length_variation_%": bone_cv,                        # 낮을수록 좋음
        "mean_jerk_m/s3": np.linalg.norm(jerk, axis=2).mean(),     # 낮을수록 부드러움
        "mean_accel_m/s2": np.linalg.norm(acc, axis=2).mean(),
        "spike_frames": int(((speed > 6.0).sum(axis=1) >= 5).sum()),  # 관절 5개 이상이 6m/s 넘게 튄 프레임
        "peak_R_wrist_speed_m/s": np.percentile(speed[:, R_WRIST], 99),  # 너무 줄면 과하게 뭉갠 것
    }


def phase_consistency(raw):
    """
    정답 없이 '정확도'를 재는 방법.
    240fps에서 8프레임 간격으로 뽑을 때 시작점(phase)을 0~7로 바꾸면
    같은 동작을 30fps로 8번 따로 찍은 것과 같다. 좋은 방법이라면 8개의 결과가 같아야 한다.
    각 결과를 240Hz 시간축으로 보간해 겹친 뒤, 8개 사이의 표준편차(cm)를 잰다. 낮을수록 좋음.
    """
    from scipy.interpolate import CubicSpline
    T = len(raw)
    t_full = np.arange(T) / CAPTURE_FPS
    lo, hi = SLOW / CAPTURE_FPS * 2, (T - 1 - SLOW * 2) / CAPTURE_FPS  # 양 끝 보간 구간 제외
    grid = t_full[(t_full >= lo) & (t_full <= hi)]
    smooth_full = smooth(raw, CAPTURE_FPS)
    out = {}
    for k in ("A", "A2", "B"):
        recon = []
        for p in range(SLOW):
            if k == "A":
                s = raw[p::SLOW]
            elif k == "A2":
                s = smooth(raw[p::SLOW], OUT_FPS)
            else:
                s = smooth_full[p::SLOW]
            recon.append(CubicSpline(t_full[p::SLOW], s, axis=0)(grid))
        recon = np.stack(recon)                       # (8, T', 33, 3)
        spread = np.linalg.norm(recon - recon.mean(0), axis=3)  # 각 phase가 평균에서 벗어난 거리
        out[k] = {"phase_spread_all_cm": spread.mean() * 100,
                  "phase_spread_R_wrist_cm": spread[:, :, R_WRIST].mean() * 100}
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b5b3ad")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.grid(axis="y", color="#e8e7e3", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_trajectory(name, raw, vers):
    t_raw = np.arange(len(raw)) / CAPTURE_FPS
    t_out = np.arange(len(vers["A"])) * SLOW / CAPTURE_FPS
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    for ax, joint, jname in [(axes[0], R_WRIST, "Right wrist"), (axes[1], 28, "Right ankle")]:
        ax.plot(t_raw, raw[:, joint, 1], color=COLOR["raw"], lw=1, label="raw 240fps")
        for k in ("A", "A2", "B"):
            ax.plot(t_out, vers[k][:, joint, 1], color=COLOR[k], lw=2, label=LABEL[k],
                    marker="o" if k == "A" else None, ms=3)
        ax.set_ylabel(f"{jname} height y (m)", color="#52514e", fontsize=9)
        style(ax)
    axes[1].set_xlabel("real time (s)", color="#52514e", fontsize=9)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"{name}: joint trajectory (real-time)", x=0.01, ha="left", fontsize=11, y=1.02)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, f"{name}_trajectory.png")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    return path


def plot_bone(name, vers):
    t = np.arange(len(vers["A"])) * SLOW / CAPTURE_FPS
    fig, ax = plt.subplots(figsize=(10, 3))
    for k in ("A", "A2", "B"):
        L = np.linalg.norm(vers[k][:, R_ELBOW] - vers[k][:, R_WRIST], axis=1) * 100
        ax.plot(t, L, color=COLOR[k], lw=2, label=LABEL[k])
    ax.set_ylabel("R forearm length (cm)", color="#52514e", fontsize=9)
    ax.set_xlabel("real time (s)", color="#52514e", fontsize=9)
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, f"{name}_forearm_length.png")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    return path


def plot_foot(name, b_target, c_world, contacts):
    """위: 발 높이 + 디딤 구간 / 아래: 디딘 발의 수평 위치 (B vs C)"""
    t = np.arange(len(c_world)) / OUT_FPS
    fig, axes = plt.subplots(2, 2, figsize=(11, 5), sharex=True)
    for col, side in enumerate(("L", "R")):
        flag = contacts[side]
        for ax in axes[:, col]:
            for i in np.where(flag)[0]:
                ax.axvspan(t[i] - 0.5 / OUT_FPS, t[i] + 0.5 / OUT_FPS, color="#f0efec", lw=0)
            style(ax)
        sb, sc = sole(b_target, side), sole(c_world, side)
        axes[0, col].plot(t, sb[:, 1] * 100, color=COLOR["B"], lw=2, label=LABEL["B"] + " (+ given height fix)")
        axes[0, col].plot(t, sc[:, 1] * 100, color=COLOR["C"], lw=2, label=LABEL["C"])
        axes[0, col].set_title(f"{side} foot height (cm) — shaded = detected contact", fontsize=9.5, loc="left")
        # 디딤 구간에서의 수평 이동량 (구간 시작점 기준)
        for seq_s, k in ((sb, "B"), (sc, "C")):
            disp = np.full(len(t), np.nan)
            i = 0
            while i < len(t):
                if flag[i]:
                    s = i
                    while i < len(t) and flag[i]:
                        i += 1
                    disp[s:i] = np.linalg.norm(seq_s[s:i, [0, 2]] - seq_s[s, [0, 2]], axis=1) * 100
                else:
                    i += 1
            axes[1, col].plot(t, disp, color=COLOR[k], lw=2)
        axes[1, col].set_title(f"{side} foot drift while planted (cm)", fontsize=9.5, loc="left")
        axes[1, col].set_xlabel("real time (s)", color="#52514e", fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(name, x=0.01, ha="left", fontsize=11, y=1.0)
    fig.subplots_adjust(top=0.84, hspace=0.35, wspace=0.18, left=0.06, right=0.99)
    path = os.path.join(FIG_DIR, f"{name}_foot_contact.png")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    return path


def plot_metrics(df):
    keys = [("phase_spread_all_cm", "Phase inconsistency, all joints (cm) ↓"),
            ("mean_jerk_m/s3", "Mean jerk (m/s³) ↓"),
            ("spike_frames", "Spike frames ↓"),
            ("peak_R_wrist_speed_m/s", "Peak R-wrist speed (m/s)")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    order = ["A", "A2", "B"]
    w = 0.26
    for ax, (col, title) in zip(axes, keys):
        for i, k in enumerate(order):
            sub = df[df.version == k]
            x = np.arange(len(VIDEOS)) + (i - 1) * w
            vals = [sub[sub.video == v][col].values[0] for v in VIDEOS]
            ax.bar(x, vals, width=w - 0.03, color=COLOR[k], label=LABEL[k])
            for xi, vi in zip(x, vals):
                ax.text(xi, vi, f"{vi:.0f}" if vi >= 100 else f"{vi:.1f}" if vi >= 1 else f"{vi:.2f}",
                        ha="center", va="bottom", fontsize=7, color="#52514e")
        ax.set_xticks(np.arange(len(VIDEOS)))
        ax.set_xticklabels([v.replace("swing_", "").replace("_1", "") for v in VIDEOS])
        ax.set_title(title, fontsize=10, loc="left", color="#0b0b0b")
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.78, bottom=0.1, wspace=0.28)
    path = os.path.join(FIG_DIR, "metrics_comparison.png")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    return path


def main():
    rows = []
    for name in VIDEOS:
        raw = load_raw(name)
        print(f"\n== {name}: {len(raw)} frames @ {CAPTURE_FPS}fps = {len(raw) / CAPTURE_FPS:.2f}s real time")
        vers = make_versions(raw)
        pc = phase_consistency(raw)
        c_world, contacts = fix_foot_sliding(vers["B"], OUT_FPS)
        targets = {}
        for k, seq in vers.items():
            m = metrics(seq, OUT_FPS)
            target = create_height_corrected_target(seq)  # 기본 제공 후처리
            targets[k] = target
            rows.append({"video": name, "version": k, **m, **pc[k],
                         **foot_slide_metrics(target, contacts, OUT_FPS)})
            np.save(os.path.join(PROC_DIR, f"{name}_{k}_target.npy"), target)
            export_unity_csv(target, os.path.join(PROC_DIR, f"{name}_{k}_target.csv"))
        # C: B + 발 접지 보정 (기본 높이 보정 대신 접지 기반 바닥 맞춤)
        rows.append({"video": name, "version": "C", **metrics(c_world, OUT_FPS),
                     **foot_slide_metrics(c_world, contacts, OUT_FPS)})
        np.save(os.path.join(PROC_DIR, f"{name}_C_target.npy"), c_world)
        export_unity_csv(c_world, os.path.join(PROC_DIR, f"{name}_C_target.csv"))
        print("  figure:", plot_trajectory(name, raw, vers))
        print("  figure:", plot_bone(name, vers))
        print("  figure:", plot_foot(name, targets["B"], c_world, contacts))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "data", "output", "metrics.csv"), index=False)
    print("  figure:", plot_metrics(df))
    pd.set_option("display.width", 200)
    print("\n", df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
