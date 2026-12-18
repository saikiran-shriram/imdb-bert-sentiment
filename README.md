# IMDb Sentiment Analysis: Logistic Regression vs DistilBERT

## Overview

This project compares two approaches to IMDb movie review sentiment analysis:

1. **Logistic Regression** – A traditional machine learning model using TF-IDF features.
2. **DistilBERT** – A transformer-based deep learning model fine-tuned for binary sentiment classification.

The goal is to evaluate both models on the same test dataset and build a Streamlit application where users can compare their predictions.

## Features

- IMDb movie review sentiment classification.
- Comparison between Logistic Regression and DistilBERT.
- Fine-tuning of a pretrained DistilBERT model.
- GPU-accelerated training using PyTorch and CUDA.
- Side-by-side predictions and confidence scores.
- Interactive Streamlit web application.
- Model accuracy comparison visualization.

## Model Performance

Both models were evaluated on the same 25,000 IMDb test reviews.

| Model | Accuracy |
|---|---:|
| Logistic Regression (TF-IDF) | 91.12% |
| DistilBERT | 90.51% |

Logistic Regression achieved approximately 0.61 percentage points higher accuracy than DistilBERT in this experiment.

### Accuracy Comparison

![Model Accuracy Comparison](images/model_accuracy_comparison.png)

## Tech Stack

- **Programming Language:** Python
- **Deep Learning:** PyTorch
- **NLP & Transformers:** Hugging Face Transformers, DistilBERT
- **Machine Learning:** Scikit-learn, TF-IDF, Logistic Regression
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Development:** Jupyter Notebook, Git, GitHub

## Dataset

This project uses the IMDb Movie Reviews Dataset from Hugging Face (`stanfordnlp/imdb`).

- **Training samples:** 25,000
- **Testing samples:** 25,000
- **Unsupervised samples:** 50,000 (not used)
- **Classes:** Positive and Negative
- **Label distribution:** Balanced, with 12,500 reviews per class in both training and testing sets.

The same 25,000 test reviews were used to evaluate both models.

## Project Structure

```text
imdb-bert-sentiment/
│
├── images/
│   └── model_accuracy_comparison.png
│
├── models/
│   ├── sentiment_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── distilbert-imdb/
│
├── notebooks/
│   └── distilbert_imdb.ipynb
│
├── app.py
├── compare_app.py
├── README.md
└── requirements.txt
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/saikiran-shriram/imdb-bert-sentiment.git
cd imdb-bert-sentiment
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run compare_app.py
```

Open the local URL displayed in your terminal to use the application.

## How It Works

1. Enter an IMDb movie review in the Streamlit application.
2. The review is processed by both models.
3. Logistic Regression uses TF-IDF vectorization before prediction.
4. DistilBERT tokenizes the review and generates sentiment predictions.
5. The application displays both predictions and their confidence scores.
6. The results can be compared side by side.

## Limitations

- DistilBERT was fine-tuned for 2 epochs with a maximum sequence length of 256 tokens.
- Reviews longer than the maximum sequence length are truncated.
- Confidence scores are model outputs and are not necessarily calibrated probabilities of correctness.
- Model performance may vary with different training settings and datasets.

## Future Improvements

- Experiment with additional training epochs and hyperparameters.
- Explore improved sequence lengths and batch sizes.
- Perform more extensive error analysis.
- Evaluate both models on additional review datasets.
- Explore model deployment options.
