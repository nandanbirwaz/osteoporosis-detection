# 🦴 Osteoporosis Detection using Deep Learning

This project detects osteoporosis from spine X-ray images using a CNN model and Explainable AI (Grad-CAM).

## 🚀 Features
- CNN-based classification (Normal, Osteopenia, Osteoporosis)
- Image preprocessing (Otsu thresholding + noise removal)
- ROI extraction (L1–L4 region)
- Grad-CAM visualization (Explainable AI)
- Flask web application

## 🧠 Workflow
X-ray Image → Preprocessing → CNN → Prediction → Grad-CAM

## 📦 Installation
pip install -r requirements.txt

## ▶️ Run
python app.py

Open browser:
http://127.0.0.1:5000

## 📊 Output
- Prediction + confidence
- ROI image
- Processed image
- Grad-CAM heatmap

## 📌 Note
Grad-CAM highlights important regions influencing prediction, not exact damaged bone.

## 👨‍💻 Author
Nandan Birwaz