# src/predict.py
"""
Quick inference utilities:
- for LSTM: uses tokenizer.json + lstm_final.h5
- for BERT: uses saved HuggingFace model directory
"""
import json
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch


def predict_lstm(texts, tokenizer_json_path="tokenizer.json", model_path="lstm_final.h5", max_len=300):
    from tensorflow.keras.preprocessing.text import tokenizer_from_json
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
        tok_json = f.read()
    tokenizer = tokenizer_from_json(tok_json)
    seqs = tokenizer.texts_to_sequences(texts)
    X = pad_sequences(seqs, maxlen=max_len, padding="post")
    model = load_model(model_path)
    probs = model.predict(X).ravel()
    return probs


def predict_bert(texts, model_dir="./bert_output", device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    enc = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        outputs = model(**enc)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    return probs


if __name__ == "__main__":
    # example usage
    samples = ["This is a sample news article text.", "Another short text that looks fake."]
    try:
        p = predict_lstm(samples)
        print("LSTM probs:", p)
    except Exception as e:
        print("LSTM predict error:", e)
    try:
        p2 = predict_bert(samples, model_dir="./bert_output", device="cpu")
        print("BERT probs:", p2)
    except Exception as e:
        print("BERT predict error:", e)
