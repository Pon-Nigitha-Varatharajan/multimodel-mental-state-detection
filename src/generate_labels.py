import pickle
import pandas as pd
import os

VIDEOS_FOLDER = "dataset/videos/first_impressions_small"
ANNOTATION_FILE = "dataset/videos/annotation_training.pkl"
OUTPUT_CSV = "dataset/labels.csv"

with open(ANNOTATION_FILE, "rb") as f:
    annotations = pickle.load(f, encoding="latin1")

openness = annotations["openness"]
conscientiousness = annotations["conscientiousness"]
extraversion = annotations["extraversion"]
agreeableness = annotations["agreeableness"]
neuroticism = annotations["neuroticism"]

video_files = os.listdir(VIDEOS_FOLDER)

rows = []

for video in video_files:

    if not video.endswith(".mp4"):
        continue

    # Try matching directly
    if video in openness:
        key = video

    # Try without extension
    elif video.replace(".mp4", "") in openness:
        key = video.replace(".mp4", "")

    else:
        continue

    rows.append([
        video,
        openness[key],
        conscientiousness[key],
        extraversion[key],
        agreeableness[key],
        neuroticism[key]
    ])

df = pd.DataFrame(rows, columns=["video","O","C","E","A","N"])

df.to_csv(OUTPUT_CSV, index=False)

print("labels.csv created successfully")
print("Total labeled videos:", len(df))