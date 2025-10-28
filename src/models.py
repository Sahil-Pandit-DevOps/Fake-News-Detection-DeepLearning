# src/models.py
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam


def build_lstm_model(vocab_size, embedding_dim=100, max_len=300, lstm_units=128, dropout_rate=0.5, lr=1e-3):
    """
    Simple Bidirectional LSTM classifier.
    Input: token ids of shape (max_len,)
    Output: single sigmoid unit (binary classification).
    """
    inp = Input(shape=(max_len,), name="input_ids")
    x = Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_len, name="embedding")(inp)
    x = Bidirectional(LSTM(lstm_units, return_sequences=False), name="bilstm")(x)
    x = Dropout(dropout_rate, name="dropout")(x)
    x = Dense(64, activation="relu", name="dense")(x)
    out = Dense(1, activation="sigmoid", name="output")(x)

    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer=Adam(learning_rate=lr), loss="binary_crossentropy", metrics=["accuracy"])
    return model
