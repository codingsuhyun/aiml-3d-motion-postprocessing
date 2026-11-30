"""
보고서(PPT)용 그림 생성 → report/figs/
먼저 p1_3_slowmo_postprocess.py 를 실행해 processed/*.npy, output/metrics.csv 를 만들어 둘 것.
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from utils.viser_test import POSE_CONNECTIONS  # noqa: E402
from foot_contact import detect_contacts  # noqa: E402

LANG = os.environ.get("FIG_LANG", "ko")  # FIG_LANG=en → 영어 라벨, report/figs_en/ 에 저장
EN = {'A: 속도만 복원': 'A: speed restore only', "A': 속도 복원 → 필터": "A': speed restore → filter", 'B: 240Hz 필터 → 속도 복원': 'B: 240Hz filter → speed restore',
      'C: B + 발 접지 보정': 'C: B + foot-contact fix',
      '정면 (front)': 'Front',
      '측면 (side)': 'Side',
      '보정 전: 누운 스켈레톤': 'Before fix: skeleton lying down',
      '회전 보정 후': 'After rotation fix',
      '↑ y (위쪽)': '↑ y (up)',
      '정면 (손목 신뢰도 0.64)': 'Front (wrist visibility 0.64)',
      '측면 (손목 신뢰도 0.96)': 'Side (wrist visibility 0.96)',
      '실제 시간 (s)': 'Real time (s)',
      '오른손목 높이 (m)': 'Right wrist height (m)',
      '몸에 가려져 튀는 구간': 'Spikes when occluded by body',
      '프레임 선택에 따른 손목 오차 (cm) ↓': 'Wrist error vs. frame choice (cm) ↓',
      '떨림: 평균 jerk (m/s³) ↓': 'Jitter: mean jerk (m/s³) ↓',
      '최고 손목 속도 (m/s)': 'Peak wrist speed (m/s)',
      '정면': 'Front',
      '측면': 'Side',
      '원본 240fps': 'Raw 240fps',
      '정면 오른손목 높이 (m)': 'Front right wrist height (m)',
      '정면 왼발': 'Front L foot',
      '측면 왼발': 'Side L foot',
      '측면 오른발': 'Side R foot',
      '디딘 동안 발이 미끄러진 거리 (cm) ↓': 'Foot slide during contact (cm) ↓',
      '검은 점 = 디딘 동안의 왼발 끝 위치 (모일수록 고정됨)': 'Black dots = left toe during contact (tighter = more fixed)'}


def T(s):
    return EN.get(s, s) if LANG == "en" else s


FIG = os.path.join(ROOT, "report", "figs_en" if LANG == "en" else "figs")
os.makedirs(FIG, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#b5b3ad", "#e8e7e3", "#ffffff"
COLOR = {"A": "#eb6834", "A2": "#1baf7a", "B": "#2a78d6", "C": "#eda100"}
LABEL = {"A": T("A: 속도만 복원"), "A2": T("A': 속도 복원 → 필터"), "B": T("B: 240Hz 필터 → 속도 복원"),
         "C": T("C: B + 발 접지 보정")}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    print(p)


def read_frame(name, idx):
    cap = cv2.VideoCapture(os.path.join(ROOT, "data", "raw_videos", f"{name}.mp4"))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    return f, rot


def load_raw(path):
    d = np.load(path, allow_pickle=True)["data"].astype(float)
    return d[:, 2:5].reshape(-1, 33, 3)


def draw_skel(ax, p, color, lw=2, alpha=1.0, axes=(0, 1)):
    a, b = axes
    for i, j in POSE_CONNECTIONS:
        ax.plot([p[i, a], p[j, a]], [p[i, b], p[j, b]], color=color, lw=lw, alpha=alpha,
                solid_capstyle="round")


# 1) 원본 영상 프레임 (정면 / 측면) -----------------------------------------
def fig_video_frames():
    if not all(os.path.exists(os.path.join(ROOT, "data", "raw_videos", f"{n}.mp4")) for n in ("swing_front_1", "swing_side_1")):
        print("skip video_frames.png (data/raw_videos/*.mp4 없음)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(6, 5.2))
    for ax, (name, idx, title) in zip(axes, [("swing_front_1", 300, T("정면 (front)")),
                                             ("swing_side_1", 420, T("측면 (side)"))]):
        f, rot = read_frame(name, idx)
        f = cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE) if rot == 90 else f
        ax.imshow(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11, color=INK)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "video_frames.png")


# 2) 회전 메타데이터 문제: 보정 전 / 후 ----------------------------------------
def fig_rotation():
    before = load_raw(os.path.join(ROOT, "data", "output", "before_rotation_fix", "swing_side_1.npz"))
    after = load_raw(os.path.join(ROOT, "data", "raw_keypoints", "swing_side_1.npz"))
    t = 420
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
    for ax, seq, title, c in [(axes[0], before, T("보정 전: 누운 스켈레톤"), "#e34948"),
                              (axes[1], after, T("회전 보정 후"), "#2a78d6")]:
        draw_skel(ax, seq[t], c, lw=2.5)
        ax.scatter(seq[t, :, 0], seq[t, :, 1], s=8, color=c, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(MUTED)
        ax.text(0.02, 0.03, T("↑ y (위쪽)"), transform=ax.transAxes, fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "rotation_issue.png")


# 3) 문제 증거: 원본 오른손목 높이 (정면 vs 측면) -----------------------------
def fig_problem_wrist():
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for name, c, lab in [("swing_front_1", "#e34948", T("정면 (손목 신뢰도 0.64)")),
                         ("swing_side_1", "#2a78d6", T("측면 (손목 신뢰도 0.96)"))]:
        s = load_raw(os.path.join(ROOT, "data", "raw_keypoints", f"{name}.npz"))
        t = np.arange(len(s)) / 240
        ax.plot(t, s[:, 16, 1] - s[:, 16, 1].min(), color=c, lw=1.2, label=lab)
    ax.set_xlabel(T("실제 시간 (s)"), fontsize=9, color=INK2)
    ax.set_ylabel(T("오른손목 높이 (m)"), fontsize=9, color=INK2)
    ax.annotate(T("몸에 가려져 튀는 구간"), xy=(0.47, 0.12), xytext=(0.55, 1.08), fontsize=8.5, color=INK2,
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    ax.set_ylim(-0.03, 1.2)
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "problem_wrist.png")


# 4) 필터 비교 지표 (A / A' / B) ---------------------------------------------
def fig_metrics():
    df = pd.read_csv(os.path.join(ROOT, "data", "output", "metrics.csv"))
    keys = [("phase_spread_R_wrist_cm", T("프레임 선택에 따른 손목 오차 (cm) ↓")),
            ("mean_jerk_m/s3", T("떨림: 평균 jerk (m/s³) ↓")),
            ("peak_R_wrist_speed_m/s", T("최고 손목 속도 (m/s)"))]
    videos = ["swing_front_1", "swing_side_1"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    w = 0.26
    for ax, (col, title) in zip(axes, keys):
        for i, k in enumerate(["A", "A2", "B"]):
            vals = [df[(df.video == v) & (df.version == k)][col].values[0] for v in videos]
            x = np.arange(2) + (i - 1) * w
            ax.bar(x, vals, width=w - 0.03, color=COLOR[k], label=LABEL[k])
            for xi, vi in zip(x, vals):
                ax.text(xi, vi, f"{vi:.0f}" if vi >= 100 else f"{vi:.1f}" if vi >= 1 else f"{vi:.2f}",
                        ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_xticks(range(2))
        ax.set_xticklabels([T("정면"), T("측면")], fontsize=10)
        ax.set_title(title, fontsize=10.5, loc="left", color=INK)
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.76, bottom=0.1, wspace=0.25)
    save(fig, "metrics_filter.png")


# 5) 필터 비교 궤적 (정면 오른손목) -------------------------------------------
def fig_trajectory():
    raw = load_raw(os.path.join(ROOT, "data", "raw_keypoints", "swing_front_1.npz"))
    from p1_3_slowmo_postprocess import make_versions, SLOW, CAPTURE_FPS
    vers = make_versions(raw)
    t_raw = np.arange(len(raw)) / CAPTURE_FPS
    t_out = np.arange(len(vers["A"])) * SLOW / CAPTURE_FPS
    fig, ax = plt.subplots(figsize=(11, 2.9))
    base = raw[:, 16, 1].min()
    ax.plot(t_raw, raw[:, 16, 1] - base, color=MUTED, lw=1, label=T("원본 240fps"))
    for k in ("A", "A2", "B"):
        ax.plot(t_out, vers[k][:, 16, 1] - base, color=COLOR[k], lw=2, label=LABEL[k],
                marker="o" if k == "A" else None, ms=3)
    ax.set_xlabel(T("실제 시간 (s)"), fontsize=9, color=INK2)
    ax.set_ylabel(T("정면 오른손목 높이 (m)"), fontsize=9, color=INK2)
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=4, frameon=False, fontsize=9.5)
    save(fig, "trajectory_front.png")


# 6) 발 미끄러짐: B vs C 막대 + 스트로보 ---------------------------------------
def fig_foot():
    df = pd.read_csv(os.path.join(ROOT, "data", "output", "metrics.csv"))
    cats = [("swing_front_1", "L", T("정면 왼발")), ("swing_side_1", "L", T("측면 왼발")),
            ("swing_side_1", "R", T("측면 오른발"))]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    w = 0.36
    for i, k in enumerate(["B", "C"]):
        vals = [df[(df.video == v) & (df.version == k)][f"slide_{s}_cm"].values[0] for v, s, _ in cats]
        x = np.arange(len(cats)) + (i - 0.5) * w
        ax.bar(x, vals, width=w - 0.04, color=COLOR[k], label=LABEL[k])
        for xi, vi in zip(x, vals):
            ax.text(xi, vi + 2, f"{vi:.0f}", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c[2] for c in cats], fontsize=9.5)
    ax.set_title(T("디딘 동안 발이 미끄러진 거리 (cm) ↓"), fontsize=10.5, loc="left", color=INK)
    ax.set_ylim(0, 235)
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "foot_slide.png")

    # 스트로보: 측면, 6프레임마다 겹쳐 그리기 (x-y 평면 = 카메라에서 본 모습)
    B = np.load(os.path.join(ROOT, "data", "processed", "swing_side_1_B_target.npy"))
    C = np.load(os.path.join(ROOT, "data", "processed", "swing_side_1_C_target.npy"))
    contacts = detect_contacts(np.load(os.path.join(ROOT, "data", "processed", "swing_side_1_B_target.npy")), 30)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4), sharey=True)
    frames = range(0, len(B), 6)
    for ax, seq, k in [(axes[0], B, "B"), (axes[1], C, "C")]:
        for n, t in enumerate(frames):
            draw_skel(ax, seq[t], COLOR[k], lw=1.2, alpha=0.18 + 0.6 * n / len(frames), axes=(0, 1))
        m = contacts["L"]  # 왼발: 거의 내내 디디고 있는 발
        ax.scatter(seq[m, 31, 0], seq[m, 31, 1], s=6, color=INK, zorder=4)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_aspect("equal")
        ax.set_title(LABEL[k], fontsize=10, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].text(0.0, -0.12, T("검은 점 = 디딘 동안의 왼발 끝 위치 (모일수록 고정됨)"), transform=axes[0].transAxes, fontsize=8.5,
                 color=INK2)
    fig.tight_layout()
    save(fig, "foot_strobe.png")


if __name__ == "__main__":
    fig_video_frames()
    fig_rotation()
    fig_problem_wrist()
    fig_metrics()
    fig_trajectory()
    fig_foot()
