# src/preprocess.py
import re
import pandas as pd
from sklearn.model_selection import train_test_split
import nltk

# downloads stopwords once
try:
    nltk.data.find("corpora/stopwords")
except Exception:
    nltk.download("stopwords")
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english"))


def clean_text(text, remove_stopwords=False):
    """
    Basic cleaning: lowercasing, remove urls, html tags, non-alphanum, extra spaces.
    Optionally remove stopwords (not necessary for BERT).
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if remove_stopwords:
        tokens = [t for t in text.split() if t not in STOPWORDS]
        return " ".join(tokens)
    return text


def load_and_preprocess(csv_path, text_col="text", label_col="label", test_size=0.2, val_size=0.1, random_state=42):
    """
    Loads CSV and returns train/val/test splits as pandas DataFrames.
    Expects csv with at least text_col and label_col.
    Normalizes label to 0/1 for real/fake.
    """
    df = pd.read_csv(csv_path)
    # drop rows missing necessary columns
    df = df.dropna(subset=[text_col, label_col]).reset_index(drop=True)

    # Normalize label: allow 'fake','true','1','0', etc.
    def norm_label(x):
        xstr = str(x).strip().lower()
        if xstr in ("fake", "1", "true", "yes"):
            return 1
        if xstr in ("real", "0", "false", "no"):
            return 0
        # fallback: try int
        try:
            return int(xstr)
        except Exception:
            return 0

    df["label"] = df[label_col].apply(norm_label)
    df["text_clean"] = df[text_col].apply(clean_text)

    # stratified split to keep class balance
    if val_size > 0:
        temp_size = test_size + val_size
        train_df, temp_df = train_test_split(df, test_size=temp_size, random_state=random_state, stratify=df["label"])
        # split temp into val and test by relative sizes
        rel_val = val_size / temp_size
        val_df, test_df = train_test_split(temp_df, test_size=(1 - rel_val), random_state=random_state, stratify=temp_df["label"])
    else:
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df["label"])
        val_df = None

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True) if val_df is not None else None, test_df.reset_index(drop=True)


if __name__ == "__main__":
    # quick test
    train, val, test = load_and_preprocess("data/fake_news.csv")
    print("Train:", len(train), "Val:", len(val) if val is not None else 0, "Test:", len(test))
