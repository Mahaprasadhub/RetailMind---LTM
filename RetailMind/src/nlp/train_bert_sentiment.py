"""Train and save the Day 13 BERT sentiment model."""

from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, TrainingArguments, Trainer

from src.nlp.bert_sentiment import (
    BertReviewDataset,
    SENTIMENT_MODEL_DIR,
    SENTIMENT_OUTPUT_DIR,
    DEFAULT_SENTIMENT_MODEL,
    compute_sentiment_metrics,
    ensure_bert_model_available,
    load_sentiment_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def train_bert_sentiment(
    dataset_directory: str | Path | None = None,
    max_reviews: int | None = 10_000,
    model_name: str = DEFAULT_SENTIMENT_MODEL,
    max_length: int = 128,
    batch_size: int = 8,
    epochs: int = 2,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    random_state: int = 42,
    model_directory: str | Path | None = None,
    output_directory: str | Path | None = None,
) -> dict:
    """Fine-tune a BERT sentiment classifier on the local review data."""
    split = load_sentiment_dataset(
        dataset_directory=dataset_directory,
        max_reviews=max_reviews,
        random_state=random_state,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    train_dataset = BertReviewDataset(split["train_texts"], split["train_labels"], tokenizer, max_length=max_length)
    val_dataset = BertReviewDataset(split["val_texts"], split["val_labels"], tokenizer, max_length=max_length)
    test_dataset = BertReviewDataset(split["test_texts"], split["test_labels"], tokenizer, max_length=max_length)
    if not split["val_texts"]:
        val_dataset = test_dataset

    model_dir = Path(model_directory) if model_directory is not None else SENTIMENT_MODEL_DIR
    output_dir = Path(output_directory) if output_directory is not None else SENTIMENT_OUTPUT_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(model_dir / "runs"),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=10,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_sentiment_metrics,
    )
    trainer.train()

    final_eval = trainer.evaluate(eval_dataset=test_dataset)
    metrics = {"test": final_eval}
    model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    metadata = {
        "model_name": model_name,
        "model_directory": str(model_dir),
        "output_directory": str(output_dir),
        "dataset_summary": split["summary"],
        "train_size": len(split["train_texts"]),
        "val_size": len(split["val_texts"]),
        "test_size": len(split["test_texts"]),
        "max_length": max_length,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "metrics": metrics,
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    try:
        ensure_bert_model_available()
        metadata = train_bert_sentiment()
    except (FileNotFoundError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps({"model_directory": metadata["model_directory"], "train_size": metadata["train_size"]}, indent=2))


if __name__ == "__main__":
    main()
