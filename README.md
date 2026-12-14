# English → French Translator App (Seq2Seq + Attention)

مشروع ترجمة آلية من الإنجليزي للفرنساوي مبني بـ TensorFlow / Keras مع واجهة ويب بـ Streamlit.

## محتويات المشروع
- `machine_translation_project.ipynb`: النوتبوك الكامل للشرح، بناء الموديلات، التدريب، والتقييم (BLEU).
- `train_and_export.py`: سكريبت بايثون مستقل لتدريب موديل `GRU with Attention` وتصدير ملفاته في مجلد `artifacts/`.
- `app.py`: واجهة الويب بـ Streamlit.
- `translator.py`: كود تحميل الموديل والـ tokenizers وتنفيذ الترجمة.
- `artifacts/`: الموديلات المتدرّبة جاهزة (`bidirectional_gru_seq2seq_model.h5`, `deep_gru_seq2seq_model.h5`, `gru_with_attention_model.h5`) + `en_tokenizer.json` + `fr_tokenizer.json` + `config.json`.
- `requirements.txt`: المكتبات المطلوبة.

---

## طريقة التشغيل على أي جهاز

1. **فك ضغط الملف** وافتح الـ Terminal / Command Prompt جوه المجلد `en_fr_translator_app`.
2. **ثبّت المكتبات المطلوبة** (مرة واحدة فقط):
   ```bash
   pip install -r requirements.txt
   ```
3. **شغّل تطبيق الويب مباشرة** (الموديل متدرّب وجاهز جوه `artifacts/`):
   ```bash
   streamlit run app.py
   ```
4. **(اختياري) لو حابب تعيد التدريب بنفسك:**
   - شغّل السكريبت:
     ```bash
     python train_and_export.py
     ```
   - أو افتح `machine_translation_project.ipynb` وشغّل الخلايا.
