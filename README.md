# IMDB BERT Sentiment

Fine-tuning DistilBERT for movie-review sentiment classification and comparing it against a TF-IDF + Logistic Regression baseline, then serving the model through a FastAPI app.

**Status:** In progress (starts Dec 9, 2026)

## Goal

Rebuild my earlier IMDB sentiment classifier with a transformer, measure whether it actually improves on the baseline, and understand why.

## Dataset

- IMDB Dataset of 50,000 movie reviews (25,000 positive, 25,000 negative)
- Same 80/20 train/test split (`random_state=42`) for every model, so the comparison is fair

## Results

| Model | Test accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| TF-IDF (5,000 features) + Logistic Regression | 89.4% | - | - | - |
| DistilBERT (fine-tuned) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

_Numbers are filled in only after I measure them on the held-out test set._

## Plan

- [ ] Re-run the TF-IDF baseline and record precision, recall and F1
- [ ] Wrap the baseline in a FastAPI `/predict` endpoint
- [ ] Fine-tune DistilBERT on Google Colab (free GPU)
- [ ] Evaluate on the same test split and compare with the baseline
- [ ] Error analysis: review 20-30 misclassified reviews and note why (sarcasm, mixed sentiment, etc.)
- [ ] Swap the BERT model into the API
- [ ] Deploy on Hugging Face Spaces
- [ ] Add a live demo link and screenshots

## Tech stack

Python, Pandas, Scikit-learn, Hugging Face Transformers, PyTorch, FastAPI, Google Colab

## Repository structure (planned)

```
imdb-bert-sentiment/
├── notebooks/       # baseline and DistilBERT fine-tuning notebooks
├── app/             # FastAPI application
├── requirements.txt
└── README.md
```

## Error analysis

_To be written after evaluation._

## Author

Saikiran Shriram — [GitHub](https://github.com/saikiran-shriram) | [LinkedIn](https://linkedin.com/in/saikiran-shriram)
