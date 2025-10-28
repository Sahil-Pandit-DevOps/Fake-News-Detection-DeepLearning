# 📰 Fake News Detection Using Deep Learning

A Natural Language Processing (NLP) project that classifies news articles as *real* or *fake* using deep learning techniques like **LSTM** and **BERT**.

---

## 🚀 Overview
This project aims to combat misinformation by automatically detecting fake news articles. It leverages NLP preprocessing, deep learning models, and explainability tools to enhance model transparency.

---

## 🧠 Model Architectures
- **LSTM (Long Short-Term Memory)** – A recurrent neural network that captures word sequences and context.
- **BERT (Bidirectional Encoder Representations from Transformers)** – A pre-trained transformer-based model fine-tuned for binary classification.

---

## 🧰 Tech Stack
- Python 3.10+
- TensorFlow / Keras
- PyTorch
- HuggingFace Transformers
- scikit-learn
- pandas, numpy, matplotlib
- NLTK

---

## 📊 Dataset
Dataset used: *Fake News Dataset* (Kaggle or equivalent).  
Each record contains:
- `title` – headline of the article  
- `text` – full article body  
- `label` – 1 for fake, 0 for real  

File path: `data/fake_news.csv`

---

## ⚙️ Installation
```bash
git clone https://github.com/Sahil-Pandit-DevOps/Fake-News-Detection-DeepLearning.git
cd Fake-News-Detection-DeepLearning
pip install -r requirements.txt
