
"""Simple Streamlit web UI for the English-to-French translation project."""

from pathlib import Path

import streamlit as st

from translator import load_artifacts, load_translation_model, translate_sentence

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

EXAMPLE_SENTENCES = [
    "new jersey is sometimes quiet during autumn , and it is snowy in april .",
    "california is usually quiet during march , and it is usually hot in june .",
    "the united states is usually chilly during july , and it is usually freezing in november .",
]

st.set_page_config(
    page_title="English → French Translator",
    page_icon="🌐",
    layout="centered",
)

st.title("🌐 English → French Translator")
st.caption(
    "Powered by three Seq2Seq models trained in "
    "machine_translation_project.ipynb"
)


@st.cache_resource
def get_artifacts():
    return load_artifacts(ARTIFACTS_DIR)


@st.cache_resource
def get_model(model_path: str):
    return load_translation_model(Path(model_path))


try:
    config, en_tokenizer, fr_tokenizer = get_artifacts()

except FileNotFoundError as exc:
    st.error(
        "Some translation artifacts are missing. "
        "Make sure the model files and JSON tokenizers are inside "
        "the artifacts folder."
    )
    st.code(str(exc))
    st.stop()

except Exception as exc:
    st.error(f"Failed to load translation artifacts: {exc}")
    st.stop()


# Available models
model_names = list(config.models.keys())

if not model_names:
    st.error("No models were found in config.json.")
    st.stop()


# Select model
default_index = (
    model_names.index("GRU with Attention")
    if "GRU with Attention" in model_names
    else 0
)

selected_model_name = st.selectbox(
    "Choose translation model:",
    model_names,
    index=default_index,
)

selected_model_filename = config.models[selected_model_name]
selected_model_path = ARTIFACTS_DIR / selected_model_filename

if not selected_model_path.exists():
    st.error(f"Model file not found: {selected_model_path}")
    st.stop()


# Load selected model
try:
    model = get_model(str(selected_model_path.resolve()))

except Exception as exc:
    st.error(
        f"Could not load {selected_model_name}. "
        f"Model loading error: {exc}"
    )
    st.stop()


st.success(f"Loaded model: {selected_model_name}")


# Input examples
if "input_text" not in st.session_state:
    st.session_state.input_text = EXAMPLE_SENTENCES[0]


st.write("**Example sentences from the training vocabulary:**")

cols = st.columns(len(EXAMPLE_SENTENCES))

for idx, example in enumerate(EXAMPLE_SENTENCES):
    if cols[idx].button(
        f"Example {idx + 1}",
        use_container_width=True,
    ):
        st.session_state.input_text = example


english_text = st.text_area(
    "Enter your English sentence:",
    key="input_text",
    height=100,
    placeholder=(
        "Example: california is usually quiet during march, "
        "and it is usually hot in june."
    ),
)


# Translation
if st.button(
    "Translate to French",
    type="primary",
    use_container_width=True,
):

    if not english_text.strip():
        st.info("Please enter an English sentence first.")

    else:
        try:
            with st.spinner(f"Translating using {selected_model_name}..."):

                result = translate_sentence(
                    english_text,
                    model=model,
                    en_tokenizer=en_tokenizer,
                    fr_tokenizer=fr_tokenizer,
                    config=config,
                )

            st.subheader("French Translation")

            if result.french_text:
                st.success(result.french_text)

            else:
                st.warning(
                    "The model did not generate any words. "
                    "The sentence may contain words outside its vocabulary."
                )

            if result.unknown_words:
                st.info(
                    "Words not found in the model vocabulary: "
                    + ", ".join(f"`{word}`" for word in result.unknown_words)
                )

        except Exception as exc:
            st.error(f"Translation failed: {exc}")


# Model information
with st.expander("Model and tokenizer information"):

    st.write(f"**Selected model:** {selected_model_name}")

    st.write(
        f"**English vocabulary:** "
        f"{len(en_tokenizer.word_index):,} words"
    )

    st.write(
        f"**French vocabulary:** "
        f"{len(fr_tokenizer.word_index):,} words"
    )

    st.write(
        f"**Maximum English length:** "
        f"{config.max_english_length}"
    )

    st.write(
        f"**Maximum French length:** "
        f"{config.max_french_length}"
    )

    st.write("**Available models:**")

    for name, filename in config.models.items():
        st.write(f"- {name}: `{filename}`")
