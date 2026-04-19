import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import torch
import cv2
import tempfile

from torchvision import transforms
from torchvision.models import resnet18
import torch.nn as nn

# =========================
# UI
# =========================
st.set_page_config(page_title="AI Personality Predictor", layout="centered")

st.title("🎥 AI Personality Prediction from Video")
st.write("Upload a video and AI will predict personality traits.")

# =========================
# Trait Info
# =========================
trait_meaning = {
    "Openness": "Creativity, curiosity, and willingness to try new things.",
    "Conscientiousness": "Self-discipline, organization, and responsibility.",
    "Extraversion": "Sociability, energy, and enthusiasm.",
    "Agreeableness": "Kindness, friendliness, and cooperation.",
    "Neuroticism": "Emotional sensitivity and stress levels."
}

def level(score):
    if score < 0.33:
        return "Low"
    elif score < 0.66:
        return "Medium"
    else:
        return "High"

# =========================
# LOAD AUDIO FEATURES
# =========================
@st.cache_resource
def load_audio():
    return pd.read_csv("dataset/audio_features.csv")

audio_df = load_audio()

# =========================
# MODEL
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
        out = torch.sigmoid(out)

        return out

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PersonalityModel().to(device)

    model.load_state_dict(
        torch.load("models/personality_model.pth", map_location=device)
    )

    model.eval()

    return model, device

model, device = load_model()

# =========================
# TRANSFORM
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
# AUDIO FEATURE FETCH
# =========================
def get_audio_features(video_name):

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
# PREDICTION
# =========================
def predict_video(video_path, video_name):

    frames = extract_frames(video_path)

    if len(frames) == 0:
        return np.zeros(5)

    images = [transform(f) for f in frames]
    images = torch.stack(images).unsqueeze(0).to(device)

    audio = get_audio_features(video_name).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(images, audio)

    return output.squeeze(0).cpu().numpy()

# =========================
# FILE UPLOAD
# =========================
uploaded_file = st.file_uploader("Upload Video (MP4)", type=["mp4"])

if uploaded_file:

    st.video(uploaded_file)
    st.write("### 🔍 Analyzing personality...")

    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.write(uploaded_file.read())
    video_path = temp_file.name

    video_name = uploaded_file.name

    prediction = predict_video(video_path, video_name)

    traits = list(trait_meaning.keys())

    df = pd.DataFrame({
        "Trait": traits,
        "Score": prediction
    })

    # =========================
    # VISUALIZATION
    # =========================
    st.subheader("📊 Personality Chart")
    st.bar_chart(df.set_index("Trait"))

    fig = px.line_polar(df, r="Score", theta="Trait", line_close=True)
    fig.update_traces(fill='toself')
    st.plotly_chart(fig)

    # =========================
    # INTERPRETATION
    # =========================
    st.subheader("🧠 Personality Interpretation")

    for trait, score in zip(traits, prediction):

        lvl = level(score)

        st.markdown(f"### {trait} : **{lvl}**")
        st.progress(float(score))
        st.write(f"Score : {round(score,2)}")
        st.write(trait_meaning[trait])

    # =========================
    # ENHANCED INSIGHTS
    # =========================
    st.subheader("📝 Detailed Personality Insights")

    op, cons, ext, agr, neu = prediction

    # Extraversion
    st.write("🔹 Social Behavior:")
    st.write("Highly social" if ext > 0.6 else "Moderately social" if ext > 0.4 else "Reserved")

    # Conscientiousness
    st.write("🔹 Work Style:")
    st.write("Highly organized" if cons > 0.6 else "Balanced" if cons > 0.4 else "Flexible")

    # Openness
    st.write("🔹 Creativity:")
    st.write("Highly creative" if op > 0.6 else "Moderately creative" if op > 0.4 else "Prefers routine")

    # Agreeableness
    st.write("🔹 Interaction:")
    st.write("Very cooperative" if agr > 0.6 else "Balanced" if agr > 0.4 else "Independent")

    # Neuroticism
    st.write("🔹 Emotional Stability:")
    st.write("Sensitive" if neu > 0.6 else "Moderate" if neu > 0.4 else "Stable")

    # =========================
    # CONFIDENCE
    # =========================
    st.subheader("📈 Prediction Confidence")

    confidence = 1 - np.std(prediction)
    st.write(f"Confidence Score: {round(confidence*100,2)}%")

    # =========================
    # FINAL AI SUMMARY
    # =========================
    st.subheader("🤖 AI Conclusion")

    summary = ""

    summary += "social and expressive, " if ext > 0.5 else "reserved and calm, "
    summary += "organized, " if cons > 0.5 else "flexible, "
    summary += "creative." if op > 0.5 else "routine-oriented."

    st.write("This person appears to be " + summary)