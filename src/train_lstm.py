# src/train_lstm.py
import argparse
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

from src.preprocess import load_and_preprocess
from src.models import build_lstm_model


def train_lstm(data_csv, max_len=300, vocab_size=20000, embedding_dim=100, batch_size=32, epochs=10, model_out="lstm_best.h5"):
    train_df, val_df, test_df = load_and_preprocess(data_csv, text_col="text", label_col="label")

    # use only 'text_clean' and 'label'
    X_train = train_df["text_clean"].astype(str).tolist()
    y_train = train_df["label"].astype(int).tolist()

    X_val = val_df["text_clean"].astype(str).tolist() if val_df is not None else []
    y_val = val_df["label"].astype(int).tolist() if val_df is not None else []

    X_test = test_df["text_clean"].astype(str).tolist()
    y_test = test_df["label"].astype(int).tolist()

    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train)

    X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=max_len, padding="post")
    X_val_seq = pad_sequences(tokenizer.texts_to_sequences(X_val), maxlen=max_len, padding="post") if X_val else None
    X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=max_len, padding="post")

    model = build_lstm_model(vocab_size=vocab_size, embedding_dim=embedding_dim, max_len=max_len)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ModelCheckpoint(model_out, save_best_only=True, monitor="val_loss"),
    ]

    if X_val_seq is not None:
        history = model.fit(
            X_train_seq,
            np.array(y_train),
            validation_data=(X_val_seq, np.array(y_val)),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
        )
    else:
        history = model.fit(X_train_seq, np.array(y_train), epochs=epochs, batch_size=batch_size, callbacks=callbacks)

    # Evaluate on test set
    preds = model.predict(X_test_seq, batch_size=batch_size).ravel()
    preds_bin = (preds >= 0.5).astype(int)

    print("Classification report:")
    print(classification_report(y_test, preds_bin))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds_bin))

    # Save final model and tokenizer (tokenizer as json)
    model.save("lstm_final.h5")
    # Save tokenizer
    import json
    with open("tokenizer.json", "w", encoding="utf-8") as f:
        f.write(tokenizer.to_json())

    print("Training complete. Models saved: lstm_final.h5, tokenizer.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_csv", help="Path to CSV file with columns text,label")
    parser.add_argument("--max_len", type=int, default=300)
    parser.add_argument("--vocab_size", type=int, default=20000)
    parser.add_argument("--embedding_dim", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    train_lstm(
        data_csv=args.data_csv,
        max_len=args.max_len,
        vocab_size=args.vocab_size,
        embedding_dim=args.embedding_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )
