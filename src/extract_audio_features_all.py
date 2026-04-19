import os
import librosa
import numpy as np
import pandas as pd

# =========================
# Paths
# =========================
AUDIO_FOLDER = "dataset/audio"
OUTPUT_FILE = "dataset/audio_features.csv"

# =========================
# Helper: clean name
# =========================
def clean_name(name):
    name = name.replace(".wav", "")
    name = name.lstrip("-")
    return name

# =========================
# Extract MFCC
# =========================
def extract_mfcc(audio_path):

    try:
        y, sr = librosa.load(audio_path, duration=10)

        # Handle empty audio
        if len(y) == 0:
            return np.zeros(13)

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

        mfcc_mean = np.mean(mfcc.T, axis=0)

        return mfcc_mean

    except Exception as e:
        print(f"⚠️ Error processing {audio_path}: {e}")
        return np.zeros(13)

# =========================
# Process all audio files
# =========================
data = []

audio_files = sorted([f for f in os.listdir(AUDIO_FOLDER) if f.endswith(".wav")])

print("Total audio files:", len(audio_files))

for i, audio in enumerate(audio_files):

    print(f"Processing {i+1}/{len(audio_files)}: {audio}")

    audio_path = os.path.join(AUDIO_FOLDER, audio)

    features = extract_mfcc(audio_path)

    # ✅ Clean name
    video_name = clean_name(audio) + ".mp4"

    row = [video_name] + features.tolist()

    data.append(row)

# =========================
# Save to CSV
# =========================
columns = ["video"] + [f"mfcc_{i}" for i in range(13)]

df = pd.DataFrame(data, columns=columns)

df.to_csv(OUTPUT_FILE, index=False)

print("\n✅ Audio features saved to:", OUTPUT_FILE)