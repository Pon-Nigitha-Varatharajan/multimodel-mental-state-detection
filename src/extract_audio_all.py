import os
from moviepy.editor import VideoFileClip

# =========================
# Paths
# =========================
VIDEO_FOLDER = "dataset/videos/first_impressions_small"
AUDIO_FOLDER = "dataset/audio"

os.makedirs(AUDIO_FOLDER, exist_ok=True)

# =========================
# Extract audio function
# =========================
def extract_audio(video_path, output_path):

    try:
        clip = VideoFileClip(video_path)

        if clip.audio is None:
            print(f"❌ No audio in: {video_path}")
            clip.close()
            return

        clip.audio.write_audiofile(output_path, verbose=False, logger=None)

        clip.close()  # ✅ VERY IMPORTANT

        print(f"✅ Saved: {output_path}")

    except Exception as e:
        print(f"⚠️ Error processing {video_path}: {e}")

# =========================
# Loop through videos
# =========================
video_files = [f for f in os.listdir(VIDEO_FOLDER) if f.endswith(".mp4")]

print("Total videos:", len(video_files))

for i, video in enumerate(video_files):

    print(f"\nProcessing {i+1}/{len(video_files)}: {video}")

    video_path = os.path.join(VIDEO_FOLDER, video)

    # ✅ Clean name
    video_name = video.replace(".mp4", "")
    audio_name = f"{video_name}.wav"

    audio_path = os.path.join(AUDIO_FOLDER, audio_name)

    extract_audio(video_path, audio_path)

print("\n🎉 All audio files extracted successfully!")