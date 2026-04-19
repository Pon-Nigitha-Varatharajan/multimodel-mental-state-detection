Here’s a clean, professional, resume-ready README.md tailored to your project + your Kaggle dataset 👇

⸻

:::writing{variant=“standard” id=“48291”}

🧠 Multimodal Personality Prediction from Video

📌 Overview

This project predicts Big Five personality traits (OCEAN) from short videos using a multimodal deep learning approach. It combines visual (video frames) and audio (speech features) to generate personality scores between 0 and 1.

⸻

🎯 Problem Statement

Given a video of a person speaking, the model predicts:
	•	Openness (O)
	•	Conscientiousness (C)
	•	Extraversion (E)
	•	Agreeableness (A)
	•	Neuroticism (N)

This is treated as a regression problem.

⸻

📊 Dataset

Dataset used:
👉 https://www.kaggle.com/datasets/muhammadwaqas786/first-impressions

📌 Description
	•	Derived from the ChaLearn First Impressions challenge
	•	Contains ~10,000 short video clips (~15 seconds each)
	•	Videos are annotated with Big Five personality traits (0–1 scale)
	•	Includes train / validation / test splits (3:1:1 ratio)  ￼

📂 Structure

dataset/
├── videos/
├── audio/
├── frames/
├── labels.csv
├── audio_features.csv


⸻

⚙️ Tech Stack
	•	Deep Learning: PyTorch
	•	Computer Vision: OpenCV, ResNet18
	•	Audio Processing: Librosa (MFCC)
	•	Frontend: Streamlit
	•	Others: NumPy, Pandas, Matplotlib

⸻

🏗️ Project Architecture

1️⃣ Video Processing
	•	Extract frames using OpenCV
	•	Resize to 224×224
	•	Pass through ResNet18 for feature extraction

2️⃣ Audio Processing
	•	Extract audio from video
	•	Convert to MFCC features
	•	Process using CNN

3️⃣ Multimodal Fusion
	•	Combine video + audio embeddings
	•	Pass through fully connected layers
	•	Output 5 personality scores

⸻

🤖 Model Architecture
	•	Video Model: Pretrained ResNet18
	•	Audio Model: CNN on MFCC features
	•	Fusion Model: Concatenation + Fully Connected Layers

⸻

🚀 How to Run

1️⃣ Clone Repository

git clone https://github.com/Pon-Nigitha-Varatharajan/multimodel-mental-state-detection.git
cd personality-prediction

2️⃣ Create Environment

python -m venv venv
source venv/bin/activate

3️⃣ Install Dependencies

pip install -r requirements.txt

4️⃣ Train Model

python src/train.py

5️⃣ Run App

streamlit run app/streamlit_app.py


⸻

📈 Evaluation Metrics
	•	Mean Absolute Error (MAE)
	•	Mean Squared Error (MSE)

⸻

🖥️ Streamlit App Features
	•	Upload video
	•	Automatic feature extraction
	•	Predict personality traits
	•	Visual display using progress bars

⸻

📦 Project Structure

DL_PROJ/
│
├── app/
│   └── streamlit_app.py
│
├── dataset/
│   ├── videos/
│   ├── audio/
│   ├── frames/
│   ├── labels.csv
│   └── audio_features.csv
│
├── models/
│   ├── personality_model.pth
│   └── cnn_lstm_model.pth
│
├── src/
│   ├── dataset.py
│   ├── extract_audio_all.py
│   ├── extract_audio_features_all.py
│   ├── extract_frames.py
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   └── split_dataset.py
│
├── requirements.txt
└── README.md


⸻

🌟 Key Features

✔ Multimodal learning (video + audio)
✔ Real-time prediction via Streamlit
✔ End-to-end pipeline (data → training → deployment)
✔ Scalable architecture

⸻

🔮 Future Improvements
	•	Add speech-to-text (Whisper)
	•	Use BERT for textual features
	•	Replace CNN with Transformers (Video Swin / ViT)
	•	Add attention-based fusion

⸻

📌 Resume Highlights
	•	Developed an end-to-end multimodal deep learning system
	•	Combined computer vision and audio processing techniques
	•	Implemented feature fusion for personality prediction
	•	Deployed model using Streamlit for real-time inference

⸻

⚠️ Note
	•	Dataset is not included due to size
	•	Download it from the Kaggle link above

⸻
