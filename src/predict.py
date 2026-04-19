import os
import cv2
import torch
import numpy as np
import pandas as pd

from torchvision import transforms
from torchvision.models import resnet18
import torch.nn as nn
import torch.nn.functional as F

# =========================
# Paths
# =========================
MODEL_PATH = "models/personality_model.pth"
VIDEO_FOLDER = "dataset/videos/first_impressions_small"
LABEL_FILE = "dataset/videos/test_labels.csv"
AUDIO_CSV = "dataset/audio_features.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Load audio features ONCE (IMPORTANT)
# =========================
audio_df = pd.read_csv(AUDIO_CSV)

# =========================
# MODEL (MULTIMODAL)
# =========================
class PersonalityModel(nn.Module):

    def __init__(self, hidden_size=128):
        super().__init__()

        self.cnn = resnet18(weights=None)
        self.cnn.fc = nn.Identity()

        self.lstm = nn.LSTM(512, hidden_size, batch_first=True)

        self.fc = nn.Linear(hidden_size + 13, 5)

    def forward(self, images, audio):

        B, T, C, H, W = images.size()

        x = images.view(B*T, C, H, W)
        features = self.cnn(x)

        features = features.view(B, T, 512)

        lstm_out, _ = self.lstm(features)

        video_feat = lstm_out[:, -1, :]

        combined = torch.cat([video_feat, audio], dim=1)

        out = self.fc(combined)
        out = torch.sigmoid(out)  # 🔥 ensures output [0,1]

        return out

# =========================
# Load Model
# =========================
model = PersonalityModel().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

print("Model loaded successfully")

# =========================
# Transform
# =========================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# AUDIO FEATURES
# =========================
def extract_audio_features(video_name):

    row = audio_df[audio_df["video"] == video_name]

    if len(row) == 0:
        return torch.zeros(13)

    values = row.iloc[0, 1:].values.astype(np.float32)

    return torch.tensor(values)

# =========================
# FRAME EXTRACTION
# =========================
def extract_frames(video_path, seq_len=16):

    frames = []
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Could not open:", video_path)
        return frames

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    indices = np.linspace(0, max(total_frames-1, 0), seq_len).astype(int)

    frame_id = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_id in indices:
            frame = cv2.resize(frame, (224,224))
            frames.append(frame)

        frame_id += 1

    cap.release()

    while len(frames) < seq_len and len(frames) > 0:
        frames.append(frames[-1])

    return frames

# =========================
# PREDICT SINGLE VIDEO
# =========================
def predict_video(video_path, video_name):

    frames = extract_frames(video_path)

    if len(frames) == 0:
        return torch.zeros(5)

    images = [transform(f) for f in frames]
    images = torch.stack(images).unsqueeze(0).to(device)

    audio = extract_audio_features(video_name).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(images, audio)

    return output.squeeze(0).cpu()

# =========================
# EVALUATION
# =========================
labels_df = pd.read_csv(LABEL_FILE)

all_preds = []
all_labels = []

video_files = [v for v in os.listdir(VIDEO_FOLDER) if v.endswith(".mp4")]

for video in video_files:

    video_path = os.path.join(VIDEO_FOLDER, video)

    pred = predict_video(video_path, video)

    row = labels_df[labels_df["video"] == video]

    if len(row) == 0:
        continue

    true = torch.tensor(
        row[["O","C","E","A","N"]].values[0],
        dtype=torch.float32
    )

    all_preds.append(pred)
    all_labels.append(true)

# =========================
# METRICS
# =========================
all_preds = torch.stack(all_preds)
all_labels = torch.stack(all_labels)

mse = F.mse_loss(all_preds, all_labels)
mae = F.l1_loss(all_preds, all_labels)

accuracy = (1 - mae.item()) * 100

print("\nEvaluation Results")
print("----------------------")
print("MSE:", round(mse.item(), 4))
print("MAE:", round(mae.item(), 4))
print("Approx Accuracy:", round(accuracy, 2), "%")

# =========================
# SAMPLE OUTPUT
# =========================
traits = ["Openness","Conscientiousness","Extraversion","Agreeableness","Neuroticism"]

example_pred = all_preds[0]

print("\nExample Video Prediction")
for t, v in zip(traits, example_pred):
    print(t, ":", round(v.item(), 3))