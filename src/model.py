import torch
import torch.nn as nn
from torchvision.models import resnet18


# =========================
# Multimodal Model
# =========================
class PersonalityModel(nn.Module):

    def __init__(self, hidden_size=128):
        super().__init__()

        # -------- CNN backbone --------
        self.cnn = resnet18(weights=None)
        self.cnn.fc = nn.Identity()  # output = 512

        # -------- LSTM for temporal learning --------
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        # -------- Final layer (video + audio) --------
        self.fc = nn.Linear(hidden_size + 13, 5)  # 13 = MFCC features

    def forward(self, images, audio):

        # images shape: (B, T, C, H, W)
        B, T, C, H, W = images.size()

        # CNN
        x = images.view(B*T, C, H, W)
        features = self.cnn(x)  # (B*T, 512)

        # reshape for LSTM
        features = features.view(B, T, 512)

        # LSTM
        lstm_out, _ = self.lstm(features)

        # take last timestep
        video_feat = lstm_out[:, -1, :]  # (B, hidden_size)

        # concat audio
        combined = torch.cat([video_feat, audio], dim=1)

        # final output
        out = self.fc(combined)
        out = torch.sigmoid(out)   # 🔥 IMPORTANT
        return out


# =========================
# Load model
# =========================
def get_model(device="cpu"):

    model = PersonalityModel().to(device)

    try:
        model.load_state_dict(
            torch.load("models/personality_model.pth", map_location=device)
        )
        print("✅ Model loaded")
    except:
        print("⚠️ No pretrained model found, using fresh model")

    model.eval()

    return model