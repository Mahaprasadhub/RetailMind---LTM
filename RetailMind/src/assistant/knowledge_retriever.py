"""Knowledge-base retrieval for product and policy information."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRODUCT_CATALOG_PATH = PROJECT_ROOT / "data" / "knowledge_base" / "product_information.json"
POLICY_PATH = PROJECT_ROOT / "data" / "knowledge_base" / "support_policies.txt"


def _ensure_knowledge_base() -> None:
    PRODUCT_CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not PRODUCT_CATALOG_PATH.exists():
        sample_catalog = {
            "products": [
                {
                    "product_id": "SKU-1001",
                    "name": "RetailMind Smart Speaker",
                    "category": "Electronics",
                    "description": "Compact speaker with voice assistant support and stereo pairing.",
                    "shipping_policy": "Standard shipping takes 3-5 business days in the continental US.",
                    "return_policy": "Returns are accepted within 30 days of delivery for unopened products.",
                    "support_email": "support@retailmind.example",
                    "warranty": "12-month limited hardware warranty.",
                },
                {
                    "product_id": "SKU-1002",
                    "name": "RetailMind Fitness Tracker",
                    "category": "Wearables",
                    "description": "Tracker with heart-rate monitoring, sleep insights, and activity goals.",
                    "shipping_policy": "Free shipping over $50 and delivery in 2-4 business days.",
                    "return_policy": "Returns are accepted within 14 days for defective or unused items.",
                    "support_email": "wearables@retailmind.example",
                    "warranty": "6-month device warranty.",
                },
            ]
        }
        PRODUCT_CATALOG_PATH.write_text(json.dumps(sample_catalog, indent=2), encoding="utf-8")
    if not POLICY_PATH.exists():
        POLICY_PATH.write_text(
            "Return policy: products can be returned within 30 days for unopened items and within 14 days for defective products.\n"
            "Shipping policy: standard delivery takes 3-5 business days; expedited shipping is available at checkout.\n"
            "Refund timing: approved refunds are processed within 5-7 business days after the return is inspected.\n"
            "Order support: customers can contact support@retailmind.example for order changes and missing shipments.\n",
            encoding="utf-8",
        )


def load_product_catalog(path: str | Path | None = None) -> dict[str, Any]:
    _ensure_knowledge_base()
    target = Path(path) if path is not None else PRODUCT_CATALOG_PATH
    with target.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict) and "products" in payload:
        return payload
    return {"products": []}


def load_support_policy(path: str | Path | None = None) -> str:
    _ensure_knowledge_base()
    target = Path(path) if path is not None else POLICY_PATH
    return target.read_text(encoding="utf-8")


def _tokenise(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class KnowledgeRetriever:
    """Retrieves knowledge based on keyword overlap and simple scoring."""

    def __init__(self, product_catalog_path: str | Path | None = None, policy_path: str | Path | None = None) -> None:
        self.product_catalog_path = Path(product_catalog_path) if product_catalog_path is not None else PRODUCT_CATALOG_PATH
        self.policy_path = Path(policy_path) if policy_path is not None else POLICY_PATH
        self.catalog = load_product_catalog(self.product_catalog_path)
        self.policies = load_support_policy(self.policy_path)
        self._semantic_stores = {}

    def retrieve_semantic_passages(self, query: str, limit: int = 3, *, index_dir=None, filters=None, knowledge_base=None):
        """Opt-in Day 18 retrieval only; existing lexical assistant behavior stays intact."""
        if knowledge_base is None:
            from src.rag.store import KnowledgeBase
            target = Path(index_dir or PROJECT_ROOT / "outputs/day18/knowledge_base").resolve()
            if target not in self._semantic_stores:
                self._semantic_stores[target] = KnowledgeBase(target)
            knowledge_base = self._semantic_stores[target]
        return knowledge_base.search(query, top_k=limit, filters=filters)

    def retrieve_knowledge(self, query: str, limit: int = 3) -> dict[str, Any]:
        query_tokens = _tokenise(query)
        if not query_tokens:
            return {"products": [], "policy_matches": []}

        scored_products: list[tuple[float, dict[str, Any]]] = []
        for product in self.catalog.get("products", []):
            product_text = " ".join(
                str(value) for value in [
                    product.get("name"),
                    product.get("category"),
                    product.get("description"),
                    product.get("shipping_policy"),
                    product.get("return_policy"),
                    product.get("support_email"),
                    product.get("warranty"),
                ]
            )
            score = len(query_tokens & _tokenise(product_text))
            if score > 0:
                scored_products.append((score, product))

        policy_matches = []
        for sentence in re.split(r"(?<=[.!?])\s+", self.policies):
            sentence_tokens = _tokenise(sentence)
            score = len(query_tokens & sentence_tokens)
            if score > 0:
                policy_matches.append({"sentence": sentence.strip(), "score": score})

        ranked_products = [product for _, product in sorted(scored_products, key=lambda item: item[0], reverse=True)[:limit]]
        ranked_policies = sorted(policy_matches, key=lambda item: item["score"], reverse=True)[:limit]
        return {
            "products": ranked_products,
            "policy_matches": ranked_policies,
            "query": query,
        }

    def retrieve_product_info(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        return self.retrieve_knowledge(query, limit=limit)["products"]

    def retrieve_policy_context(self, query: str, limit: int = 3) -> list[str]:
        return [match["sentence"] for match in self.retrieve_knowledge(query, limit=limit)["policy_matches"]]
