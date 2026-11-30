"""
발 미끄러짐(foot sliding) 보정.

원인
    MediaPipe world 좌표는 '골반 중심 = 항상 원점'이다.
    실제로는 발이 땅에 고정되고 골반이 움직이는데, 데이터에서는 골반이 고정이라
    그 움직임이 거꾸로 '발이 미끄러지는 것'처럼 보인다.

방법
    1) 발 접지 감지   : 발이 (다른 발 대비) 충분히 낮고, 다른 발에 비해 느리면 '디딤'
    2) 골반 이동 복원 : 디딘 발은 땅에서 움직이지 않는다 → 디딘 발이 움직인 만큼
                        몸 전체(root)를 반대로 옮긴다. 수직도 디딘 발이 바닥(y=0)에 오도록.
    3) 발 고정        : 그래도 남는 작은 미끄러짐은 디딘 구간 동안 발 관절을 핀으로 고정.
    (기본 높이 보정처럼 '매 프레임 가장 낮은 발 = 0'으로 맞추지 않으므로 들썩임도 줄어든다)

입력/출력: (T,33,3), y가 위쪽, 단위 m, 골반 중심 좌표 → 월드 좌표
"""
import numpy as np
from scipy.signal import butter, filtfilt

FEET = {"L": {"ankle": 27, "heel": 29, "toe": 31}, "R": {"ankle": 28, "heel": 30, "toe": 32}}

# ---------------- 파라미터 ----------------
HEIGHT_THR = 0.05     # 발이 '가장 낮은 발'보다 이만큼(m) 이하로 높으면 바닥에 있다고 봄
REL_SPEED_THR = 0.6   # 두 발이 다 낮을 때, 두 발 사이 상대속도(m/s)가 이보다 크면 한쪽은 움직이는 중
MIN_RUN = 3           # 이보다 짧은 디딤/뜸 구간은 노이즈로 보고 메움 (프레임)
ROOT_CUTOFF_HZ = 4.0  # 복원한 root 이동 경로를 살짝 부드럽게
LOCK_BLEND = 3        # 발 고정 시작/끝에서 몇 프레임에 걸쳐 섞을지


def sole(seq, side):
    """발바닥 대표점: 수평은 뒤꿈치·발끝 평균, 높이는 둘 중 낮은 쪽."""
    h, t = seq[:, FEET[side]["heel"]], seq[:, FEET[side]["toe"]]
    p = (h + t) / 2
    p[:, 1] = np.minimum(h[:, 1], t[:, 1])
    return p


def _clean_runs(flag, min_run):
    """짧은 True/False 구간 제거."""
    f = flag.copy()
    for target in (False, True):  # 먼저 짧은 '뜸'을 메우고, 그다음 짧은 '디딤'을 지움
        i = 0
        while i < len(f):
            if f[i] == target:
                j = i
                while j < len(f) and f[j] == target:
                    j += 1
                if j - i < min_run and i > 0 and j < len(f):
                    f[i:j] = not target
                i = j
            else:
                i += 1
    return f


def detect_contacts(seq, fps):
    """returns dict side -> bool (T,)"""
    L, R = sole(seq, "L"), sole(seq, "R")
    low = np.minimum(L[:, 1], R[:, 1])
    cL = L[:, 1] - low < HEIGHT_THR
    cR = R[:, 1] - low < HEIGHT_THR

    # 두 발 다 바닥 근처인데 서로 빠르게 멀어지거나 가까워지면 → 더 빨리 움직이는 발은 디딤이 아님
    vL = np.r_[0, np.linalg.norm(np.diff(L[:, [0, 2]], axis=0), axis=1)] * fps
    vR = np.r_[0, np.linalg.norm(np.diff(R[:, [0, 2]], axis=0), axis=1)] * fps
    rel = np.r_[0, np.linalg.norm(np.diff((L - R)[:, [0, 2]], axis=0), axis=1)] * fps
    both = cL & cR & (rel > REL_SPEED_THR)
    cL[both & (vL > vR)] = False
    cR[both & (vR >= vL)] = False

    return {"L": _clean_runs(cL, MIN_RUN), "R": _clean_runs(cR, MIN_RUN)}


def recover_root(seq, contacts, fps):
    """디딘 발이 땅에 고정되도록 root(몸 전체) 이동 경로를 복원. returns (T,3)"""
    T = len(seq)
    soles = {s: sole(seq, s) for s in ("L", "R")}
    root = np.zeros((T, 3))
    vel_xz = np.zeros(2)
    ry = np.full(T, np.nan)

    for t in range(T):
        planted = [s for s in ("L", "R") if contacts[s][t]]
        # 수직: 디딘 발바닥이 y=0 에 오도록
        if planted:
            ry[t] = -np.mean([soles[s][t, 1] for s in planted])
        if t == 0:
            continue
        # 수평: 직전 프레임에도 디뎠던 발만 기준으로 사용
        anchored = [s for s in planted if contacts[s][t - 1]]
        if anchored:
            d = np.mean([soles[s][t, [0, 2]] - soles[s][t - 1, [0, 2]] for s in anchored], axis=0)
            vel_xz = -d
        else:
            vel_xz = vel_xz * 0.9  # 공중: 직전 속도를 조금씩 줄이며 유지
        root[t, [0, 2]] = root[t - 1, [0, 2]] + vel_xz

    # 공중 구간 높이는 앞뒤 디딤 높이로 보간
    idx = np.arange(T)
    ok = ~np.isnan(ry)
    root[:, 1] = np.interp(idx, idx[ok], ry[ok]) if ok.any() else -np.minimum(
        soles["L"][:, 1], soles["R"][:, 1])

    b, a = butter(2, ROOT_CUTOFF_HZ / (fps / 2))
    if T > 15:
        root = filtfilt(b, a, root, axis=0)
    return root


def lock_feet(world, contacts):
    """디딘 구간 동안 발 관절(발목·뒤꿈치·발끝)을 디딘 순간 위치에 고정 (부드럽게 섞기)."""
    out = world.copy()
    T = len(world)
    for side, flag in contacts.items():
        joints = list(FEET[side].values())
        t = 0
        while t < T:
            if not flag[t]:
                t += 1
                continue
            s = t
            while t < T and flag[t]:
                t += 1
            e = t  # [s, e)
            sp = sole(world[s:e], side)
            target = np.median(sp[:, [0, 2]], axis=0)      # 디딘 위치 (수평)
            for k in range(s, e):
                w = min(1.0, (k - s + 1) / LOCK_BLEND, (e - k) / LOCK_BLEND)
                off = np.zeros(3)
                off[[0, 2]] = target - sp[k - s, [0, 2]]
                off[1] = -sp[k - s, 1]                     # 발바닥을 바닥에
                out[k, joints] += w * off
    return out


def fix_foot_sliding(seq, fps):
    """골반 중심 (T,33,3) → 발이 땅에 붙은 월드 좌표 (T,33,3), contacts"""
    contacts = detect_contacts(seq, fps)
    world = seq + recover_root(seq, contacts, fps)[:, None, :]
    world = lock_feet(world, contacts)
    # 디딤과 디딤 사이(고정이 풀린 프레임)에 발이 바닥 아래로 들어가면 그 발만 바닥 위로 올림
    for side in ("L", "R"):
        deficit = np.maximum(0.0, -sole(world, side)[:, 1])
        world[:, list(FEET[side].values()), 1] += deficit[:, None]
    return world, contacts


def foot_slide_metrics(world, contacts, fps):
    """디딘 동안 발이 수평으로 움직인 거리 / 바닥에서 뜬 높이"""
    res = {}
    for side, flag in contacts.items():
        p = sole(world, side)
        both = flag[1:] & flag[:-1]
        step = np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1)
        res[f"slide_{side}_cm"] = step[both].sum() * 100
        res[f"contact_{side}_%"] = flag.mean() * 100
    return res
