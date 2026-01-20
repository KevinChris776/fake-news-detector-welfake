import streamlit as st
import pickle
import re

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("📰 Fake News Detector for Students")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

news_text = st.text_area("Enter News Article Text")

if st.button("Check News"):
    if news_text.strip() == "":
        st.warning("Please enter text")
    else:
        cleaned = clean_text(news_text)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]

        # WELFake labels
        if prediction == 0:
            st.success("✅ This news is REAL")
        else:
            st.error("❌ This news is FAKE")
