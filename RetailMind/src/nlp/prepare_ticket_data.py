"""Create a review-derived support-ticket proxy dataset for Day 13."""

from __future__ import annotations

import json
from pathlib import Path

from src.nlp.bert_sentiment import build_review_text, normalize_binary_label
from src.nlp.load_reviews import load_reviews

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TICKET_DATASET_PATH = PROJECT_ROOT / "data" / "day13" / "ticket_proxy_dataset.csv"
TICKET_METADATA_PATH = PROJECT_ROOT / "outputs" / "day13" / "ticket_routing" / "ticket_metadata.json"

RULES = {
    "Product Quality": [
        "quality", "defect", "broke", "broken", "poor", "bad", "cheap", "damaged", "material", "fit",
        "size", "terrible", "awful", "flimsy", "stitching", "color",
    ],
    "Delivery and Shipping": [
        "delivery", "shipping", "arrived", "late", "package", "shipment", "tracking", "postal", "courier",
        "ship", "arrive", "delay", "missing",
    ],
    "Returns and Refunds": [
        "return", "refund", "reimburse", "exchange", "replacement", "cancelled", "cancelled", "returned",
        "claimed", "refunds",
    ],
    "Billing and Payment": [
        "bill", "billing", "charge", "charged", "payment", "invoice", "card", "credit", "money", "price",
        "cost", "charged me",
    ],
}


def assign_ticket_category(text: str) -> tuple[str | None, str | None]:
    """Apply explicit, review-derived routing rules and return a category plus the evidence used."""
    cleaned = (text or "").lower()
    if not cleaned:
        return None, None
    for category, keywords in RULES.items():
        matched = [keyword for keyword in keywords if keyword in cleaned]
        if len(matched) >= 1:
            return category, ", ".join(sorted(set(matched))[:3])
    return None, None


def prepare_ticket_data(
    dataset_directory: str | Path | None = None,
    max_reviews: int | None = 10_000,
    min_category_examples: int = 30,
    output_csv_path: str | Path | None = None,
    output_metadata_path: str | Path | None = None,
) -> dict:
    """Create a proxy support-ticket dataset from product reviews."""
    records, _, _ = load_reviews(dataset_directory=dataset_directory, max_reviews=max_reviews)
    rows = []
    counts = {category: 0 for category in RULES}
    reasons = {}
    skipped = 0

    for record in records:
        review_text = build_review_text(record)
        category, rationale = assign_ticket_category(review_text)
        if category is None:
            skipped += 1
            continue
        label = next(key for key, value in enumerate(RULES) if value == category)
        rows.append({
            "label": label,
            "category": category,
            "reason": rationale,
            "text": review_text,
            "sentiment_label": normalize_binary_label(record["label"]),
        })
        counts[category] += 1
        reasons.setdefault(category, []).append(rationale)

    if not rows:
        raise ValueError("No review-derived ticket examples were created. The keyword rules were too restrictive for the available data.")

    used_path = Path(output_csv_path) if output_csv_path else TICKET_DATASET_PATH
    used_metadata_path = Path(output_metadata_path) if output_metadata_path else TICKET_METADATA_PATH
    used_path.parent.mkdir(parents=True, exist_ok=True)
    used_metadata_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["label", "category", "reason", "text", "sentiment_label"]
    with used_path.open("w", newline="", encoding="utf-8") as csv_file:
        import csv

        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "dataset_path": str(used_path),
        "record_count": len(rows),
        "skipped_count": skipped,
        "class_counts": counts,
        "category_order": list(RULES.keys()),
        "min_category_examples": min_category_examples,
        "notes": "This is a proxy support-ticket dataset derived from Amazon reviews and is not a real support-ticket corpus.",
    }
    used_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    print(json.dumps(prepare_ticket_data(), indent=2))
