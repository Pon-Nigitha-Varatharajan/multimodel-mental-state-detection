import os
import torch
import pandas as pd

from torch.utils.data import DataLoader, random_split
from torchvision import transforms

import torch.nn as nn
import torch.optim as optim

# IMPORT UPDATED DATASET + MODEL
from dataset import VideoDataset
from model import PersonalityModel

# =========================
# Transforms
# =========================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# Dataset (NOW WITH AUDIO)
# =========================
dataset = VideoDataset(
    frame_folder="frames",
    labels_csv="dataset/videos/train_labels.csv",
    audio_csv="dataset/audio_features.csv",   # ⭐ NEW
    transform=transform,
    seq_len=16
)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training on device:", device)

# =========================
# Model
# =========================
model = PersonalityModel().to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# =========================
# Training
# =========================
EPOCHS = 30

for epoch in range(EPOCHS):

    # ---- TRAIN ----
    model.train()
    train_loss = 0

    for images, audio, labels in train_loader:   # ⭐ UPDATED

        images = images.to(device)
        audio = audio.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images, audio)  # ⭐ UPDATED

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ---- VALIDATION ----
    model.eval()
    val_loss = 0
    mae_total = 0

    with torch.no_grad():
        for images, audio, labels in val_loader:  # ⭐ UPDATED

            images = images.to(device)
            audio = audio.to(device)
            labels = labels.to(device)

            outputs = model(images, audio)  # ⭐ UPDATED

            loss = criterion(outputs, labels)
            val_loss += loss.item()

            mae = torch.mean(torch.abs(outputs - labels))
            mae_total += mae.item()

    val_loss /= len(val_loader)
    mae_avg = mae_total / len(val_loader)

    print(f"Epoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val MAE: {mae_avg:.4f}")
    print("-"*40)

# =========================
# Save Model
# =========================
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/personality_model.pth")  # ⭐ NEW NAME

print("✅ Multimodal model saved successfully!")