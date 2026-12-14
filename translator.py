"""Inference utilities for the English-to-French Seq2Seq translator app."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json


@dataclass(frozen=True)
class TranslatorConfig:
    """Configuration values exported alongside the trained models."""

    max_english_length: int
    max_french_length: int
    start_token: str
    end_token: str
    models: dict[str, str]


@dataclass(frozen=True)
class TranslationResult:
    """Result of translating a single English sentence."""

    french_text: str
    unknown_words: list[str]


def load_artifacts(artifacts_dir: Path) -> tuple[TranslatorConfig, Any, Any]:
    """Load config.json and both Keras tokenizers from artifacts_dir."""
    config_path = artifacts_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing {config_path}. Run Section 12 in machine_translation_project.ipynb first."
        )

    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    config = TranslatorConfig(
        max_english_length=int(raw_config["max_english_length"]),
        max_french_length=int(raw_config["max_french_length"]),
        start_token=raw_config["start_token"],
        end_token=raw_config["end_token"],
        models=dict(raw_config["models"]),
    )

    en_tokenizer = tokenizer_from_json(
        (artifacts_dir / "en_tokenizer.json").read_text(encoding="utf-8")
    )
    fr_tokenizer = tokenizer_from_json(
        (artifacts_dir / "fr_tokenizer.json").read_text(encoding="utf-8")
    )
    return config, en_tokenizer, fr_tokenizer


def load_translation_model(model_path: Path) -> tf.keras.Model:
    """Load a saved .keras Seq2Seq translation model."""
    return tf.keras.models.load_model(model_path)


def _find_unknown_words(sentence: str, en_tokenizer: Any) -> list[str]:
    """Return whitespace-separated tokens that are absent from the English vocabulary."""
    # Match Keras Tokenizer default punctuation stripping for a helpful UI hint.
    filters = set(en_tokenizer.filters)
    cleaned = "".join(" " if ch in filters else ch for ch in sentence.lower())
    return [word for word in cleaned.split() if word not in en_tokenizer.word_index]


def _ids_to_text(
    token_ids: list[int],
    index_to_word: dict[int, str],
    start_token: str,
    end_token: str,
) -> str:
    """Convert generated French token IDs back into a readable string."""
    words: list[str] = []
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
    """Translate an English sentence into French using greedy decoding."""
    normalized = sentence.lower().strip()
    if not normalized:
        return TranslationResult(french_text="", unknown_words=[])

    unknown_words = _find_unknown_words(normalized, en_tokenizer)

    enc_seq = en_tokenizer.texts_to_sequences([normalized])
    encoder_input = pad_sequences(
        enc_seq,
        maxlen=config.max_english_length,
        padding="post",
        truncating="post",
    )

    index_to_word = {index: word for word, index in fr_tokenizer.word_index.items()}
    generated = [fr_tokenizer.word_index[config.start_token]]

    for _ in range(config.max_french_length):
        decoder_input = pad_sequences(
            [generated],
            maxlen=config.max_french_length,
            padding="post",
            truncating="post",
        )
        probabilities = model.predict([encoder_input, decoder_input], verbose=0)
        next_id = int(np.argmax(probabilities[0, len(generated) - 1]))

        if next_id == 0:
            break

        next_word = index_to_word.get(next_id)
        if next_word is None or next_word == config.end_token:
            break

        generated.append(next_id)

    french_text = _ids_to_text(
        generated[1:],
        index_to_word=index_to_word,
        start_token=config.start_token,
        end_token=config.end_token,
    )
    return TranslationResult(french_text=french_text, unknown_words=unknown_words)
