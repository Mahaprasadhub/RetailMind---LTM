"""Ingest real product/policy sources into LangChain Documents with provenance."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.multimodal.catalog import file_hash, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRODUCTS = PROJECT_ROOT / "data/knowledge_base/product_information.json"
DEFAULT_POLICIES = PROJECT_ROOT / "data/knowledge_base/support_policies.txt"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/day18"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def bounded_int(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}.")


def source_state(path):
    path = Path(path).resolve()
    if path.is_file() and path.stat().st_size > 50_000_000:
        raise ValueError(f"Source exceeds the 50 MB input limit: {path}")
    return {"path": str(path), "sha256": file_hash(path) if path.is_file() else None}


def check_sources(states):
    for state in states:
        if source_state(state["path"]) != state:
            raise ValueError(f"Source changed or disappeared: {state['path']}. Rebuild the knowledge base.")


def collect_corpus(product_sources=None, document_sources=None, *, product_limit=100):
    bounded_int(product_limit, "product_limit", 1, 10000)
    products = [DEFAULT_PRODUCTS] if product_sources is None else list(product_sources)
    policies = [DEFAULT_POLICIES] if document_sources is None else list(document_sources)
    if not 1 <= len(products) + len(policies) <= 100:
        raise ValueError("Provide between 1 and 100 source paths.")
    documents, skipped, states, failed_sources = [], [], [], []
    paths_seen, ids_seen = set(), set()
    product_count = 0

    def add(path, text, source_type, record_key, *, product_id=None, section=None, row=None, page=None):
        text = text.strip()
        if not text:
            raise ValueError("Empty document.")
        if len(text) > 1_000_000:
            raise ValueError("Document exceeds the 1,000,000-character limit.")
        identity = f"{path}|{source_type}|{record_key}"
        doc_id = digest(identity)
        if doc_id in ids_seen:
            raise ValueError("Duplicate document/product identifier within this source.")
        ids_seen.add(doc_id)
        metadata = {"source_path": str(path), "source_type": source_type,
                    "document_id": doc_id, "content_sha256": digest(text)}
        for key, value in (("product_id", product_id), ("section", section), ("row", row), ("page", page)):
            if value is not None:
                metadata[key] = value
        documents.append(Document(page_content=text, metadata=metadata))

    for kind, sources in (("product", products), ("policy", policies)):
        for supplied in sources:
            path = Path(supplied).resolve()
            if path in paths_seen:
                skipped.append({"source_path": str(path), "reason": "Duplicate input source."})
                continue
            paths_seen.add(path)
            accepted_before_source = len(documents)
            try:
                state = source_state(path)
                states.append(state)
                if state["sha256"] is None:
                    raise ValueError("Source file is missing.")
                if path.stat().st_size > 50_000_000:
                    raise ValueError("Source exceeds the 50 MB input limit.")
                if kind == "product":
                    if path.suffix.lower() == ".csv":
                        with path.open(encoding="utf-8-sig", newline="") as handle:
                            reader = csv.DictReader(handle)
                            if not reader.fieldnames:
                                raise ValueError("Product CSV has no header.")
                            rows = list(reader)
                    elif path.suffix.lower() == ".json":
                        payload = json.loads(path.read_text(encoding="utf-8-sig"))
                        rows = payload.get("products") if isinstance(payload, dict) else payload
                        if not isinstance(rows, list):
                            raise ValueError("Product JSON must contain a products list.")
                    else:
                        raise ValueError("Products require CSV or JSON metadata.")
                    if not rows:
                        raise ValueError("Empty product source.")
                    source_product_ids = set()
                    for row_number, row in enumerate(rows, 1):
                        if product_count >= product_limit:
                            skipped.append({"source_path": str(path), "row": row_number,
                                            "reason": "Product subset limit reached; remaining rows not inspected."})
                            break
                        try:
                            if not isinstance(row, dict) or None in row:
                                raise ValueError("Malformed product record.")
                            raw_id = row.get("product_id") or row.get("id") or row.get("sku")
                            if raw_id is None or not str(raw_id).strip():
                                raise ValueError("Missing product ID.")
                            product_id = str(raw_id).strip()
                            if path.suffix.lower() == ".csv":
                                product_id = f"fashion:{product_id}"
                            if product_id in source_product_ids:
                                raise ValueError("Duplicate product ID.")
                            source_product_ids.add(product_id)
                            fields = []
                            for key in ("name", "productDisplayName", "description", "category", "masterCategory",
                                        "subCategory", "articleType", "baseColour", "gender", "usage",
                                        "shipping_policy", "return_policy", "warranty", "support_email"):
                                value = row.get(key)
                                if value is not None and str(value).strip():
                                    fields.append(f"{key.replace('_', ' ')}: {str(value).strip()}")
                            if not fields:
                                raise ValueError("No descriptive product fields.")
                            add(path, f"Product ID: {product_id}\n" + "\n".join(fields), "product", product_id,
                                product_id=product_id, row=row_number)
                            product_count += 1
                        except ValueError as exc:
                            skipped.append({"source_path": str(path), "row": row_number, "reason": str(exc)})
                elif path.suffix.lower() == ".json":
                    payload = json.loads(path.read_text(encoding="utf-8-sig"))
                    rows = payload.get("faqs", payload.get("documents")) if isinstance(payload, dict) else payload
                    if not isinstance(rows, list) or not rows:
                        raise ValueError("Policy JSON requires a nonempty faqs/documents list.")
                    for row_number, row in enumerate(rows, 1):
                        try:
                            if not isinstance(row, dict):
                                raise ValueError("Malformed policy/FAQ record.")
                            if row.get("question") and row.get("answer"):
                                text = f"Question: {row['question']}\nAnswer: {row['answer']}"
                                source_type = "faq"
                            else:
                                text = str(row.get("text") or row.get("content") or "")
                                source_type = "policy"
                            add(path, text, source_type, row.get("id", row_number),
                                section=row.get("title") or row.get("question"), row=row_number, page=row.get("page"))
                        except ValueError as exc:
                            skipped.append({"source_path": str(path), "row": row_number, "reason": str(exc)})
                elif path.suffix.lower() in (".txt", ".md", ".markdown"):
                    text = path.read_text(encoding="utf-8-sig").strip()
                    if not text:
                        raise ValueError("Empty document source.")
                    sections = []
                    heading, buffer = "Introduction", []
                    for line in text.splitlines():
                        match = re.match(r"^#{1,6}\s+(.+)$", line)
                        if match:
                            if "\n".join(buffer).strip():
                                sections.append((heading, "\n".join(buffer)))
                            heading, buffer = match.group(1), [line]
                        else:
                            buffer.append(line)
                    if "\n".join(buffer).strip():
                        sections.append((heading, "\n".join(buffer)))
                    for index, (title, content) in enumerate(sections):
                        add(path, content, "policy", f"section:{index}", section=title)
                else:
                    raise ValueError("Policy sources must be text, Markdown or JSON.")
                if len(documents) == accepted_before_source and not (kind == "product" and product_count >= product_limit):
                    raise ValueError("Source contains no usable documents; inspect skipped records.")
            except (OSError, UnicodeError, ValueError, csv.Error) as exc:
                skipped.append({"source_path": str(path), "reason": str(exc)})
                failed_sources.append(str(path))
    return documents, {"sources": states, "skipped": skipped, "document_count": len(documents),
                       "product_count": product_count, "product_limit": product_limit, "failed_sources": failed_sources,
                       "accepted": [doc.metadata for doc in documents]}


def chunk_documents(documents, embedder, *, chunk_size=180, overlap=30):
    bounded_int(chunk_size, "chunk_size", 8, 2048)
    bounded_int(overlap, "overlap", 0, chunk_size - 1)
    capacity = embedder.settings()["max_content_tokens"]
    if chunk_size > capacity:
        raise ValueError(f"chunk_size exceeds the embedding model's {capacity}-token content limit.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap,
        length_function=embedder.token_length, separators=["\n\n", "\n", ". ", " ", ""],
        strip_whitespace=True)
    chunks = []
    for document in documents:
        parts = splitter.split_documents([document])
        for order, part in enumerate(parts):
            if len(chunks) >= 50000:
                raise ValueError("Corpus exceeds the 50,000-chunk limit; reduce sources/subset.")
            embedder.validate_texts([part.page_content])
            part.metadata.update({"chunk_order": order, "chunk_sha256": digest(part.page_content),
                                  "chunk_id": digest(f"{document.metadata['document_id']}|{order}|{part.page_content}")})
            chunks.append(part)
    if not chunks:
        raise ValueError("No usable chunks; inspect the corpus skipped-record report.")
    return chunks
