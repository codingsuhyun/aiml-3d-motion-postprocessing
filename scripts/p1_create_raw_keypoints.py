# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def _open_youtube(url):
    # YouTube 봇 감지(BotDetection)를 피하기 위해 여러 클라이언트를 순서대로 시도
    attempts = [
        dict(client="WEB", use_po_token=True),
        dict(client="MWEB"),
        dict(client="TV"),
        dict(client="ANDROID_VR"),
        dict(client="IOS"),
    ]
    last_err = None
    for kwargs in attempts:
        try:
            yt = YouTube(url, **kwargs)
            _ = yt.title  # 여기서 BotDetection 여부가 확인됨
            print(f"[download] client={kwargs['client']} OK")
            return yt
        except Exception as e:
            print(f"[download] client={kwargs['client']} 실패: {type(e).__name__}")
            last_err = e
    raise last_err


# def download_youtube(url):
#     yt = _open_youtube(url)
#     name = yt.title.replace(" ", "_").replace("/", "_")
#     filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
#     yt.streams.filter(file_extension='mp4').first().download(
#         output_path=RAW_VIDEO_DIR,
#         filename=f"{name}.mp4"
#     )
#     print(f"🎬 Downloaded → {filepath}")
#     return filepath, name

def download_youtube(url):
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name



def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 스마트폰 세로 영상은 가로로 저장되고 '회전 메타데이터'만 붙어 있음.
    # OpenCV가 자동 회전을 안 하면 사람이 누운 상태로 BlazePose에 들어가므로 직접 세워준다.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
    ROTATE_CODE = {90: cv2.ROTATE_90_CLOCKWISE,
                   180: cv2.ROTATE_180,
                   270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rotation)
    if ROTATE_CODE is not None:
        print(f"[rotate] video has {rotation} deg rotation metadata -> rotating frames")
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if ROTATE_CODE is not None:
            frame = cv2.rotate(frame, ROTATE_CODE)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

def main():
    # 직접 찍은 영상: python scripts/p1_create_raw_keypoints.py data/raw_videos/swing_front_1.mp4 data/raw_videos/swing_side_1.mp4
    # pose_model(트래커)이 모듈 전역이라, 영상이 여러 개면 영상마다 별도 프로세스로 실행해 상태가 섞이지 않게 한다.
    if len(sys.argv) > 2:
        import subprocess
        for video_path in sys.argv[1:]:
            subprocess.run([sys.executable, os.path.abspath(__file__), video_path], check=True)
        return
    if len(sys.argv) == 2:
        video_path = sys.argv[1]
        name = os.path.splitext(os.path.basename(video_path))[0]
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
        return
    # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
    # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
    # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
    # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
    # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
    # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
    # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
    #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
    #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
    #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
    #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
    #             ]
    #url_list=["https://youtube.com/shorts/4cXq-NPj4Gc?si=RQGn3DKUdBlmh-2Y"]
    url_list=["https://www.youtube.com/shorts/P_GBbKmyDbI"] #유튜브 영상들로 할 거면 짧은 영상들로만 해야 함. 긴 영상이면 중간에 끊어져서 keypoint 추출이 안 됨.
    for url in url_list:
        video_path, name = download_youtube(url)
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name) #내가 직접 찍은 영상이면 vidio_path에 내 영상 경로 넣으면 됨(내가 찍더라도 10초 내외의 짧은 영상 추천)
        # Optional : Diverse Types of Data
    # video_path = os.path.join(RAW_VIDEO_DIR, "bedminton.mp4")
    # extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, "bedminton")


if __name__ == "__main__":
    main()
