import streamlit as st
from inference import predict_crf, predict_svm, predict_bilstm, extract_aspects, aspect_sentiment

st.set_page_config(page_title="ABSA Comparison", layout="centered")

st.title("🔍 ABSA Comparison")
st.write("Perbandingan CRF, SVM, dan BiLSTM")

model_choice = st.selectbox(
    "Pilih Model",
    ["CRF (Ekstraksi Aspek)", "SVM (Sentimen)", "BiLSTM (Full ABSA)"]
)

text = st.text_area("Masukkan ulasan:", height=150)

if st.button("Analisis"):
    if text.strip() == "":
        st.warning("Masukkan teks terlebih dahulu")
    else:

        # =============================
        # CRF
        # =============================
        if model_choice == "CRF (Ekstraksi Aspek)":
            tokens, labels = predict_crf(text)

            st.subheader("Hasil NER (CRF)")
            st.write(list(zip(tokens, labels)))

            aspects = extract_aspects(tokens, labels)
            st.subheader("Aspek:")
            st.write(aspects)

        # =============================
        # SVM
        # =============================
        elif model_choice == "SVM (Sentimen)":
            result = predict_svm(text)

            st.subheader("Hasil Sentimen (SVM)")
            st.write(result)

        # =============================
        # BiLSTM
        # =============================
        else:
            tokens, labels, sentiments = predict_bilstm(text)

            st.subheader("NER (BiLSTM)")
            st.write(list(zip(tokens, labels)))

            st.subheader("Sentimen per Token")
            st.write(sentiments)

            absa_result = aspect_sentiment(tokens, labels, sentiments)

            st.subheader("Hasil ABSA (Aspek + Sentimen)")
            for asp, sent in absa_result:
                st.write(f"{asp} → {sent}")