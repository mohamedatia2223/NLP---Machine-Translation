
"""Inference utilities for the English-to-French Seq2Seq translator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json


@tf.keras.utils.register_keras_serializable(package="App")
class NotEqual(tf.keras.layers.Layer):

    def call(self, inputs):
        return tf.not_equal(inputs, 0)


@dataclass(frozen=True)
class TranslatorConfig:
    max_english_length: int
    max_french_length: int
    start_token: str
    end_token: str
    models: dict[str, str]


@dataclass(frozen=True)
class TranslationResult:
    french_text: str
    unknown_words: list[str]


def load_artifacts(
    artifacts_dir: Path,
) -> tuple[TranslatorConfig, Any, Any]:

    config_path = artifacts_dir / "config.json"

    english_tokenizer_path = artifacts_dir / "english_tokenizer.json"
    french_tokenizer_path = artifacts_dir / "french_tokenizer.json"

    for path in (
        config_path,
        english_tokenizer_path,
        french_tokenizer_path,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact: {path}")

    raw_config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    config = TranslatorConfig(
        max_english_length=int(raw_config["max_english_length"]),
        max_french_length=int(raw_config["max_french_length"]),
        start_token=raw_config["start_token"],
        end_token=raw_config["end_token"],
        models=dict(raw_config["models"]),
    )

    en_tokenizer = tokenizer_from_json(
        english_tokenizer_path.read_text(encoding="utf-8")
    )

    fr_tokenizer = tokenizer_from_json(
        french_tokenizer_path.read_text(encoding="utf-8")
    )

    if config.start_token not in fr_tokenizer.word_index:
        raise ValueError(
            f"Start token '{config.start_token}' is missing "
            "from the French tokenizer."
        )

    if config.end_token not in fr_tokenizer.word_index:
        raise ValueError(
            f"End token '{config.end_token}' is missing "
            "from the French tokenizer."
        )

    return config, en_tokenizer, fr_tokenizer


def load_translation_model(model_path: Path) -> tf.keras.Model:

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model = tf.keras.models.load_model(
        model_path,
        compile=False,
        custom_objects={
            "NotEqual": NotEqual,
            "App>NotEqual": NotEqual,
        },
    )

    if len(model.inputs) != 2:
        raise ValueError(
            f"{model_path.name} must have two inputs: "
            "encoder input and decoder input."
        )

    return model


def _find_unknown_words(
    sentence: str,
    tokenizer: Any,
) -> list[str]:

    filters = set(tokenizer.filters)

    cleaned = "".join(
        " " if char in filters else char
        for char in sentence.lower()
    )

    words = cleaned.split()

    unknown_words = []

    for word in words:
        if word not in tokenizer.word_index:
            unknown_words.append(word)

    return list(dict.fromkeys(unknown_words))


def _ids_to_text(
    token_ids: list[int],
    index_to_word: dict[int, str],
    start_token: str,
    end_token: str,
) -> str:

    words = []

    for token_id in token_ids:

        if token_id == 0:
            continue

        word = index_to_word.get(int(token_id), "")

        if word in (start_token, end_token):
            continue

        if word:
            words.append(word)

    return " ".join(words)


def translate_sentence(
    sentence: str,
    model: tf.keras.Model,
    en_tokenizer: Any,
    fr_tokenizer: Any,
    config: TranslatorConfig,
) -> TranslationResult:

    normalized = sentence.lower().strip()

    if not normalized:
        return TranslationResult("", [])

    unknown_words = _find_unknown_words(
        normalized,
        en_tokenizer,
    )

    encoder_sequences = en_tokenizer.texts_to_sequences(
        [normalized]
    )

    encoder_input = pad_sequences(
        encoder_sequences,
        maxlen=config.max_english_length,
        padding="post",
        truncating="post",
        value=0,
    )

    index_to_word = {
        index: word
        for word, index in fr_tokenizer.word_index.items()
    }

    generated = [
        fr_tokenizer.word_index[config.start_token]
    ]

    for _ in range(config.max_french_length - 1):

        decoder_input = pad_sequences(
            [generated],
            maxlen=config.max_french_length,
            padding="post",
            truncating="post",
            value=0,
        )

        predictions = model(
            [
                encoder_input,
                decoder_input,
            ],
            training=False,
        )

        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]

        if isinstance(predictions, dict):
            predictions = next(iter(predictions.values()))

        probabilities = np.asarray(predictions)

        next_position = len(generated) - 1

        if probabilities.ndim != 3:
            raise ValueError(
                "Expected model output with shape "
                "(batch, decoder_length, vocabulary_size). "
                f"Received shape: {probabilities.shape}"
            )

        next_id = int(
            np.argmax(
                probabilities[0, next_position]
            )
        )

        if next_id == 0:
            break

        next_word = index_to_word.get(next_id)

        if next_word is None:
            break

        if next_word == config.end_token:
            break

        generated.append(next_id)

    french_text = _ids_to_text(
        generated[1:],
        index_to_word,
        config.start_token,
        config.end_token,
    )

    return TranslationResult(
        french_text=french_text,
        unknown_words=unknown_words,
    )
