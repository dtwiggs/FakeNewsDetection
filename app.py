
import streamlit as st
import joblib
import pandas as pd
import time
import re

from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide"
)

# Load trained model
MODEL_PATH = (
    Path(__file__).resolve().parent /
    "models/tfidf_logistic_regression.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Application title
st.title("📰 Fake News Detection System")

st.subheader(
    "Machine Learning and Natural Language Processing"
)

st.caption("COMP 541 | Data Mining | Group 3")

st.write(
    "Enter a news headline and article content "
    "to classify it using our trained machine "
    "learning model."
)

# Sidebar
with st.sidebar:

    st.header("Project Information")

    st.metric("Original Dataset", "44,898")
    st.metric("Cleaned Dataset", "39,100")
    st.metric("Training Records", "27,370")
    st.metric("Test Records", "5,865")
    st.metric("Test Accuracy", "98.98%")

    st.divider()

    st.header("Model Information")

    st.write("Algorithm: Logistic Regression")
    st.write("Feature Extraction: TF-IDF")
    st.write("Maximum Features: 30,000")
    st.write("Dataset Split: 70/15/15")

    st.markdown(
        "[GitHub Repository]"
        "(https://github.com/dtwiggs/FakeNewsDetection)"
    )

# User input
st.divider()

st.header("News Article Analysis")

headline = st.text_input(
    "Enter News Headline"
)

article = st.text_area(
    "Enter News Article",
    height=250
)

# Prediction
if st.button("Analyze Article", type="primary"):

    if not headline.strip() or not article.strip():

        st.warning(
            "Please enter both headline and article."
        )

    else:

        content = headline.strip() + " " + article.strip()

        content = re.sub(r"\s+", " ", content).strip()

        start = time.perf_counter()

        prediction = model.predict([content])[0]

        probabilities = model.predict_proba([content])[0]

        runtime = (time.perf_counter() - start) * 1000

        probs = dict(zip(model.classes_, probabilities))

        fake_prob = float(probs[0])
        real_prob = float(probs[1])

        confidence = float(probs[prediction])

        st.divider()

        st.header("Classification Results")

        if prediction == 0:
            st.error("Model Prediction: FAKE NEWS")
        else:
            st.success("Model Prediction: REAL NEWS")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Model Confidence",
            f"{confidence * 100:.2f}%"
        )

        col2.metric(
            "Article Word Count",
            len(article.split())
        )

        col3.metric(
            "Inference Time",
            f"{runtime:.2f} ms"
        )

        st.subheader("Classification Probabilities")

        st.write(f"Fake News: {fake_prob * 100:.2f}%")
        st.progress(fake_prob)

        st.write(f"Real News: {real_prob * 100:.2f}%")
        st.progress(real_prob)

        probability_df = pd.DataFrame({
            "News Type": ["Fake News", "Real News"],
            "Probability (%)": [
                fake_prob * 100,
                real_prob * 100
            ]
        })

        st.bar_chart(
            probability_df.set_index("News Type")
        )

# Model comparison
st.divider()

st.header("Model Performance Comparison")

comparison = pd.DataFrame({
    "Model": [
        "TF-IDF + Logistic Regression",
        "LSTM"
    ],
    "Test Accuracy (%)": [98.98, 98.58],
    "Macro F1 (%)": [98.97, 98.57],
    "Training Time (s)": [19.39, 819.05]
})

st.dataframe(comparison, hide_index=True)

st.bar_chart(
    comparison.set_index("Model")["Test Accuracy (%)"]
)

st.write(
    "Logistic Regression was selected for deployment "
    "because it achieved slightly higher accuracy "
    "with significantly lower recorded training time."
)

st.divider()

st.info(
    "This application is intended for educational "
    "and research purposes. Model predictions do "
    "not independently verify the factual accuracy "
    "of news articles."
)
