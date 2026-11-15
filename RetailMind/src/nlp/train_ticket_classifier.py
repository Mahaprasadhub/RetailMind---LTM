"""Train a Day 13 support-ticket routing classifier based on the BERT backbone."""

from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, TrainingArguments, Trainer

from src.nlp.bert_sentiment import DEFAULT_SENTIMENT_MODEL, compute_sentiment_metrics
from src.nlp.prepare_ticket_data import RULES, prepare_ticket_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIRECTORY = PROJECT_ROOT / "models" / "day13" / "bert_ticket_routing"
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "day13" / "ticket_routing"


class TicketDataset:
    """Simple dataset wrapper for multi-class ticket routing."""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = list(texts)
        self.labels = [int(label) for label in labels]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = self.texts[item]
        label = self.labels[item]
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.squeeze(0) for key, value in encoded.items()}
        encoded["labels"] = __import__("torch").tensor(label, dtype=__import__("torch").long)
        return encoded


def train_ticket_classifier(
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
    """Train a BERT model on the review-derived support-ticket proxy labels."""
    metadata = prepare_ticket_data(dataset_directory=dataset_directory, max_reviews=max_reviews)
    rows = []
    import csv

    with Path(metadata["dataset_path"]).open("r", encoding="utf-8", newline="") as csv_file:
        for record in csv.DictReader(csv_file):
            rows.append(record)

    labels = [int(row["label"]) for row in rows]
    texts = [row["text"] for row in rows]

    from sklearn.model_selection import train_test_split

    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=random_state,
        stratify=labels,
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts,
        temp_labels,
        test_size=0.5,
        random_state=random_state,
        stratify=temp_labels,
    )

    model_dir = Path(model_directory) if model_directory is not None else MODEL_DIRECTORY
    output_dir = Path(output_directory) if output_directory is not None else OUTPUT_DIRECTORY
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(RULES))
    train_dataset = TicketDataset(train_texts, train_labels, tokenizer, max_length=max_length)
    val_dataset = TicketDataset(val_texts, val_labels, tokenizer, max_length=max_length)

    args = TrainingArguments(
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
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=lambda p: compute_sentiment_metrics(p),
    )
    trainer.train()
    model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    result = {
        "model_name": model_name,
        "dataset_metadata": metadata,
        "train_size": len(train_texts),
        "val_size": len(val_texts),
        "test_size": len(test_texts),
        "categories": list(RULES.keys()),
    }
    (model_dir / "metadata.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    try:
        result = train_ticket_classifier()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
