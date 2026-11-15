# Day 13 — Transformer-based Review Intelligence

## Objective

Day 13 upgrades the Day 12 classical NLP workflow using Hugging Face Transformers and a pretrained BERT model. The goal is to keep the earlier review pipeline intact while introducing a stronger contextual model for Amazon review sentiment analysis and a review-derived support-ticket routing task.

## What we preserved

- The existing Day 12 review loader, preprocessing utilities, and TF-IDF models remain available.
- The original review prediction functions still work when the BERT model is not available.
- The repository continues to avoid inventing a dataset or claiming results that were not actually produced.

## What was added

- `src/nlp/bert_sentiment.py`: shared BERT utilities for tokenizer/model loading, batching, and inference.
- `src/nlp/train_bert_sentiment.py`: fine-tunes `bert-base-uncased` on the review data and saves the model and tokenizer.
- `src/nlp/evaluate_bert_sentiment.py`: evaluates the saved BERT model and writes the metrics.
- `src/nlp/prepare_ticket_data.py`: converts review text into a lightweight support-ticket proxy dataset.
- `src/nlp/train_ticket_classifier.py`: trains a separate BERT classifier for the proxy routing task.
- `src/nlp/predict_ticket.py`: runs inference for ticket routing.
- `src/nlp/integrate_nlp_pipeline.py`: selects the preferred sentiment pipeline and keeps a fallback to Day 12.
- `src/nlp/predict_sentiment.py`: prioritizes BERT when the saved model exists and otherwise falls back to the classical baseline.

## Design decisions

- Pretrained model: `bert-base-uncased`.
- Model tasks: review sentiment and review-derived routing categories.
- Categories: Product Quality, Delivery and Shipping, Returns and Refunds, Billing and Payment.
- The routing dataset is intentionally built from review text and is clearly documented as a proxy dataset, not production support data.

## Known limitations

- Full BERT training needs the real Amazon review dataset in `data/` and enough CPU/GPU memory.
- If the model download is blocked, the pipeline reports the issue instead of pretending the pretrained checkpoint was loaded.
- The support-ticket task is only a proxy classification benchmark and should not be treated as proof of real support-triage performance.

## Validation

The day is validated through modular scripts, a synthetic smoke-test path, and explicit failure messages when the real dataset or pretrained weights are unavailable. This keeps the repository honest while still leaving the BERT workflow in place and ready for actual execution once the full dataset and model artifacts are available.

## Day 13 execution

```powershell
python -m src.nlp.train_bert_sentiment
python -m src.nlp.evaluate_bert_sentiment
python -m src.nlp.prepare_ticket_data
python -m src.nlp.train_ticket_classifier
python -m src.nlp.predict_sentiment
python -m src.nlp.predict_ticket
```
