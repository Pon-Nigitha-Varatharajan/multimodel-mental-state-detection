import os
import torch
import pandas as pd
import numpy as np
from PIL import Image

from torch.utils.data import Dataset

# =========================
# Helper: Clean video name
# =========================
def clean_name(name):
    name = name.replace(".mp4", "")
    name = name.lstrip("-")

    # 🔥 REMOVE CLIP ID (.000, .001, etc.)
    name = name.split(".")[0]

    return name

# =========================
# Dataset (Video + Audio)
# =========================
class VideoDataset(Dataset):

    def __init__(self, frame_folder, labels_csv, audio_csv, transform=None, seq_len=16):

        self.frame_folder = frame_folder
        self.transform = transform
        self.seq_len = seq_len

        # =========================
        # Load labels
        # =========================
        self.labels_df = pd.read_csv(labels_csv)

        self.label_dict = {
            clean_name(row["video"].split(".")[0]):
            row[["O","C","E","A","N"]].values.astype("float32")
            for _, row in self.labels_df.iterrows()
        }

        # =========================
        # Load audio
        # =========================
        self.audio_df = pd.read_csv(audio_csv)

        self.audio_dict = {
            clean_name(row["video"].split(".")[0]):
            row[1:].values.astype("float32")
            for _, row in self.audio_df.iterrows()
        }

        # =========================
        # Group frames
        # =========================
        self.video_frames = {}

        for file in os.listdir(frame_folder):
            if file.endswith(".jpg"):

                vid = file.split("_frame")[0]
                vid = clean_name(vid)

                if vid not in self.video_frames:
                    self.video_frames[vid] = []

                self.video_frames[vid].append(file)

        # =========================
        # Keep only valid videos
        # =========================
        self.video_ids = [
            vid for vid in self.video_frames
            if vid in self.label_dict and vid in self.audio_dict
        ]

        print("Total valid videos:", len(self.video_ids))

        # Debug (VERY useful)
        print("Sample frame keys:", list(self.video_frames.keys())[:3])
        print("Sample label keys:", list(self.label_dict.keys())[:3])
        print("Sample audio keys:", list(self.audio_dict.keys())[:3])

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):

        vid = self.video_ids[idx]

        # =========================
        # FRAMES
        # =========================
        frames = sorted(self.video_frames[vid])

        if len(frames) >= self.seq_len:
            indices = torch.linspace(0, len(frames)-1, self.seq_len).long()
            frames = [frames[i] for i in indices]
        else:
            frames = frames + [frames[-1]] * (self.seq_len - len(frames))

        images = []

        for f in frames:
            path = os.path.join(self.frame_folder, f)
            img = Image.open(path).convert("RGB")

            if self.transform:
                img = self.transform(img)

            images.append(img)

        images = torch.stack(images)  # (T, C, H, W)

        # =========================
        # AUDIO
        # =========================
        audio_features = torch.tensor(self.audio_dict[vid], dtype=torch.float32)

        # =========================
        # LABEL
        # =========================
        label = torch.tensor(self.label_dict[vid], dtype=torch.float32)

        return images, audio_features, label