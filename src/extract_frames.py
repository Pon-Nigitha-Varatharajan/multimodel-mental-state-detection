import cv2
import os
import numpy as np

VIDEO_FOLDER = "dataset/videos/first_impressions_small"
FRAME_FOLDER = "frames"

os.makedirs(FRAME_FOLDER, exist_ok=True)

valid_extensions = (".mp4", ".avi", ".mov", ".mkv")

videos = [v for v in os.listdir(VIDEO_FOLDER) if v.lower().endswith(valid_extensions)]

total_frames = 0

print("Total videos:", len(videos))

for i, video in enumerate(videos):

    print(f"Processing {i+1}/{len(videos)}: {video}")

    video_path = os.path.join(VIDEO_FOLDER, video)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"❌ Skipping: {video}")
        continue

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_video_frames == 0:
        print(f"⚠️ Empty video: {video}")
        cap.release()
        continue

    # ✅ Uniform sampling (IMPORTANT)
    indices = np.linspace(0, total_video_frames - 1, 16).astype(int)

    frame_id = 0
    saved = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_id in indices:

            frame = cv2.resize(frame, (224, 224))

            # ✅ FIXED NAME
            video_name = video.replace(".mp4", "")
            frame_name = f"{video_name}_frame{saved}.jpg"

            cv2.imwrite(
                os.path.join(FRAME_FOLDER, frame_name),
                frame
            )

            saved += 1
            total_frames += 1

        frame_id += 1

    cap.release()

    print(f"✅ Saved {saved} frames")

print("\n🎉 Frame extraction completed!")
print("Total frames saved:", total_frames)