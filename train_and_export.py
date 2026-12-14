"""Train the GRU with Attention model from the notebook and export app artifacts."""

from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    Attention,
    Concatenate,
    Dense,
    Dropout,
    Embedding,
    GRU,
    Input,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

SEED = 42
BASE_URL = "https://raw.githubusercontent.com/udacity/aind2-nlp-capstone/master/data/"
START_TOKEN = "startseq"
END_TOKEN = "endseq"
EMBEDDING_DIM = 128
UNITS = 128
DROPOUT_RATE = 0.2
EPOCHS = 5
BATCH_SIZE = 256
EXPORT_DIR = Path(__file__).parent / "artifacts"


def download_data(filename: str) -> list[str]:
    with urllib.request.urlopen(BASE_URL + filename) as response:
        return response.read().decode("utf-8").strip().splitlines()


def make_sequences(tokenizer: Tokenizer, texts: list[str], max_length: int | None = None) -> np.ndarray:
    seqs = tokenizer.texts_to_sequences(texts)
    if max_length is None:
        max_length = max(len(s) for s in seqs)
    return pad_sequences(seqs, maxlen=max_length, padding="post", truncating="post")


def build_attention_seq2seq(
    english_vocab_size: int,
    french_vocab_size: int,
    en_length: int,
    fr_length: int,
) -> Model:
    encoder_input = Input(shape=(en_length,), name="encoder_input")
    decoder_input = Input(shape=(fr_length,), name="decoder_input")

    enc_embedding = Embedding(english_vocab_size, EMBEDDING_DIM, mask_zero=True)
    dec_embedding = Embedding(french_vocab_size, EMBEDDING_DIM, mask_zero=True)

    enc = enc_embedding(encoder_input)
    encoder_outputs, encoder_state = GRU(
        UNITS, return_sequences=True, return_state=True
    )(enc)

    dec = dec_embedding(decoder_input)
    decoder_outputs = GRU(UNITS, return_sequences=True)(dec, initial_state=encoder_state)

    q_mask = tf.keras.ops.not_equal(decoder_input, 0)
    v_mask = tf.keras.ops.expand_dims(
        tf.keras.ops.not_equal(encoder_input, 0), axis=1
    )

    context = Attention(name="cross_attention")(
        [decoder_outputs, encoder_outputs],
        mask=[q_mask, v_mask],
    )

    combined = Concatenate()([decoder_outputs, context])
    combined = Dropout(DROPOUT_RATE)(combined)
    output = Dense(french_vocab_size, activation="softmax")(combined)

    model = Model([encoder_input, decoder_input], output, name="GRU_Attention_Seq2Seq")
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        weighted_metrics=["sparse_categorical_accuracy"],
    )
    return model


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    print("Downloading dataset...")
    english_sentences = download_data("small_vocab_en")
    french_sentences = download_data("small_vocab_fr")

    pairs = [
        (en.strip().lower(), fr.strip().lower())
        for en, fr in zip(english_sentences, french_sentences)
        if en.strip() and fr.strip()
    ]
    english_sentences = [p[0] for p in pairs]
    french_sentences = [p[1] for p in pairs]
    print(f"Loaded {len(pairs):,} sentence pairs.")

    indices = np.random.permutation(len(english_sentences))
    train_end = int(0.80 * len(indices))
    val_end = int(0.90 * len(indices))

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    en_train = [english_sentences[i] for i in train_idx]
    fr_train = [french_sentences[i] for i in train_idx]
    en_val = [english_sentences[i] for i in val_idx]
    fr_val = [french_sentences[i] for i in val_idx]
    en_test = [english_sentences[i] for i in test_idx]
    fr_test = [french_sentences[i] for i in test_idx]

    fr_train_in = [f"{START_TOKEN} {s}" for s in fr_train]
    fr_train_out = [f"{s} {END_TOKEN}" for s in fr_train]
    fr_val_in = [f"{START_TOKEN} {s}" for s in fr_val]
    fr_val_out = [f"{s} {END_TOKEN}" for s in fr_val]
    fr_test_in = [f"{START_TOKEN} {s}" for s in fr_test]
    fr_test_out = [f"{s} {END_TOKEN}" for s in fr_test]

    en_tokenizer = Tokenizer()
    en_tokenizer.fit_on_texts(en_train)

    fr_tokenizer = Tokenizer()
    fr_tokenizer.fit_on_texts(fr_train_in + fr_train_out)

    en_train_seq = make_sequences(en_tokenizer, en_train)
    max_english_length = en_train_seq.shape[1]
    en_val_seq = make_sequences(en_tokenizer, en_val, max_english_length)
    en_test_seq = make_sequences(en_tokenizer, en_test, max_english_length)

    fr_train_in_seq = make_sequences(fr_tokenizer, fr_train_in)
    max_french_length = fr_train_in_seq.shape[1]
    y_train = make_sequences(fr_tokenizer, fr_train_out, max_french_length)

    fr_val_in_seq = make_sequences(fr_tokenizer, fr_val_in, max_french_length)
    y_val = make_sequences(fr_tokenizer, fr_val_out, max_french_length)

    fr_test_in_seq = make_sequences(fr_tokenizer, fr_test_in, max_french_length)
    y_test = make_sequences(fr_tokenizer, fr_test_out, max_french_length)

    train_weights = (y_train != 0).astype("float32")
    val_weights = (y_val != 0).astype("float32")
    test_weights = (y_test != 0).astype("float32")

    english_vocab_size = len(en_tokenizer.word_index) + 1
    french_vocab_size = len(fr_tokenizer.word_index) + 1

    print(
        f"Vocab -> EN: {english_vocab_size}, FR: {french_vocab_size} | "
        f"Max len -> EN: {max_english_length}, FR: {max_french_length}"
    )

    model = build_attention_seq2seq(
        english_vocab_size,
        french_vocab_size,
        max_english_length,
        max_french_length,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
    )

    print("Training GRU with Attention...")
    model.fit(
        [en_train_seq, fr_train_in_seq],
        y_train,
        sample_weight=train_weights,
        validation_data=([en_val_seq, fr_val_in_seq], y_val, val_weights),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=[early_stopping],
        verbose=2,
    )

    test_metrics = model.evaluate(
        [en_test_seq, fr_test_in_seq],
        y_test,
        sample_weight=test_weights,
        verbose=0,
        return_dict=True,
    )
    print("Test metrics:", test_metrics)

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    model_filename = "gru_with_attention_model.h5"
    model.save(EXPORT_DIR / model_filename)
    (EXPORT_DIR / "en_tokenizer.json").write_text(
        en_tokenizer.to_json(), encoding="utf-8"
    )
    (EXPORT_DIR / "fr_tokenizer.json").write_text(
        fr_tokenizer.to_json(), encoding="utf-8"
    )

    config = {
        "max_english_length": int(max_english_length),
        "max_french_length": int(max_french_length),
        "start_token": START_TOKEN,
        "end_token": END_TOKEN,
        "models": {"GRU with Attention": model_filename},
    }
    (EXPORT_DIR / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Saved all artifacts to:", EXPORT_DIR)


if __name__ == "__main__":
    main()
