
import streamlit as st
import torch
import joblib
import numpy as np

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="IMDb Sentiment Comparison",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 IMDb Movie Review Sentiment Analysis")
st.write(
    "Compare predictions from Logistic Regression "
    "and fine-tuned DistilBERT."
)


# -------------------------------
# Project Paths
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
IMAGE_PATH = BASE_DIR / "images" / "model_accuracy_comparison.png"
HF_MODEL_ID = "saikiran-shriram/imdb-distilbert-sentiment"

# -------------------------------
# Load Models
# -------------------------------

@st.cache_resource
def load_models():

    old_model = joblib.load(
        MODEL_DIR / "sentiment_model.pkl"
    )

    old_vectorizer = joblib.load(
        MODEL_DIR / "tfidf_vectorizer.pkl"
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)

    bert_model = AutoModelForSequenceClassification.from_pretrained(
    HF_MODEL_ID
    ).to(device)
    bert_model.eval()

    return old_model, old_vectorizer, tokenizer, bert_model, device


try:
    old_model, old_vectorizer, tokenizer, bert_model, device = load_models()
    st.success(f"Both models loaded successfully! Device: {device}")

except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()


# -------------------------------
# Prediction Functions
# -------------------------------

def predict_logistic_regression(review):

    features = old_vectorizer.transform([review])

    probabilities = old_model.predict_proba(features)[0]

    predicted_index = np.argmax(probabilities)

    sentiment = str(old_model.classes_[predicted_index]).capitalize()

    confidence = float(probabilities[predicted_index]) * 100

    return sentiment, round(confidence, 2)


def predict_distilbert(review):

    inputs = tokenizer(
        review,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = bert_model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)[0]

    predicted_index = torch.argmax(probabilities).item()

    sentiment = "Positive" if predicted_index == 1 else "Negative"

    confidence = probabilities[predicted_index].item() * 100

    return sentiment, round(confidence, 2)


# -------------------------------
# User Input
# -------------------------------

st.subheader("Enter a Movie Review")

review = st.text_area(
    "Write your review below:",
    placeholder="Example: This movie was amazing. The acting and storyline were fantastic!",
    height=150
)


if st.button("Analyze Sentiment", type="primary"):

    if not review.strip():
        st.warning("Please enter a movie review.")

    else:

        with st.spinner("Analyzing review..."):

            lr_sentiment, lr_confidence = predict_logistic_regression(review)

            bert_sentiment, bert_confidence = predict_distilbert(review)


        # -------------------------------
        # Display Results
        # -------------------------------

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Logistic Regression")
            st.metric("Sentiment", lr_sentiment)
            st.metric("Confidence", f"{lr_confidence:.2f}%")

        with col2:
            st.markdown("### DistilBERT")
            st.metric("Sentiment", bert_sentiment)
            st.metric("Confidence", f"{bert_confidence:.2f}%")

        st.divider()

        if lr_sentiment == bert_sentiment:
            st.success("Both models agree on the sentiment!")
        else:
            st.warning("The models disagree on the sentiment.")


# -------------------------------
# Accuracy Comparison
# -------------------------------

st.divider()

st.subheader("Model Accuracy Comparison")

if IMAGE_PATH.exists():
    st.image(
        str(IMAGE_PATH),
        caption="Accuracy on the 25,000-review IMDb test dataset"
    )
else:
    st.info("Accuracy comparison image not found.")
