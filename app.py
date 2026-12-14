"""Simple Streamlit web UI for the English-to-French translation project."""

from pathlib import Path

import streamlit as st

from translator import load_artifacts, load_translation_model, translate_sentence

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"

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
st.caption("Powered by the Seq2Seq model trained in machine_translation_project.ipynb")


@st.cache_resource
def get_artifacts():
    return load_artifacts(ARTIFACTS_DIR)


@st.cache_resource
def get_model(model_filename: str):
    return load_translation_model(ARTIFACTS_DIR / model_filename)


try:
    config, en_tokenizer, fr_tokenizer = get_artifacts()
except FileNotFoundError as exc:
    st.warning(
        "الموديل والـ Tokenizers لسه متصدّروش من النوتبوك.\n\n"
        "شغّل **Section 6** وبعدين **Section 12** في `machine_translation_project.ipynb` "
        "عشان يتعمل حفظ للملفات في مجلد `artifacts`، وبعدين اعمل Refresh للصفحة."
    )
    st.code(str(exc))
    st.stop()

model_names = list(config.models.keys())
default_index = (
    model_names.index("GRU with Attention")
    if "GRU with Attention" in model_names
    else 0
)
selected_model_name = st.selectbox("اختر الموديل:", model_names, index=default_index)
model = get_model(config.models[selected_model_name])

if "input_text" not in st.session_state:
    st.session_state.input_text = EXAMPLE_SENTENCES[0]

st.write("**جمل تجريبية من نفس قاموس التدريب:**")
cols = st.columns(len(EXAMPLE_SENTENCES))
for idx, example in enumerate(EXAMPLE_SENTENCES):
    if cols[idx].button(f"مثال {idx + 1}", use_container_width=True):
        st.session_state.input_text = example

english_text = st.text_area(
    "اكتب الجملة بالإنجليزي:",
    key="input_text",
    height=100,
    placeholder="Example: california is usually quiet during march , and it is usually hot in june .",
)

if st.button("ترجم للفرنساوي", type="primary", use_container_width=True):
    if not english_text.strip():
        st.info("من فضلك اكتب جملة إنجليزي الأول.")
    else:
        with st.spinner("جاري الترجمة..."):
            result = translate_sentence(
                english_text,
                model=model,
                en_tokenizer=en_tokenizer,
                fr_tokenizer=fr_tokenizer,
                config=config,
            )

        st.subheader("الترجمة بالفرنساوي:")
        if result.french_text:
            st.success(result.french_text)
        else:
            st.warning("الموديل مطلّعش كلمات (ممكن الجملة كلماتِها مش موجودة في قاموس التدريب).")

        if result.unknown_words:
            st.info(
                "كلمات خارج قاموس الموديل (200 كلمة فقط في الداتا): "
                + ", ".join(f"`{w}`" for w in result.unknown_words)
            )
