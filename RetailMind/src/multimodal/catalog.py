"""Prepare explicit image/text product records without the vision module's TensorFlow dependency."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "day17"


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def validate_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Missing or unreadable image: {path}") from exc


def prepare_catalog(metadata_path, *, image_dir=None, limit=100, output_path=None):
    """CSV styles use fashion:<id>; JSON products retain their supplied product_id."""
    if type(limit) is not int or not 1 <= limit <= 10000:
        raise ValueError("limit must be an integer between 1 and 10000.")
    source = Path(metadata_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Catalog metadata not found: {source}. Supply local styles.csv or product JSON.")
    images = Path(image_dir).resolve() if image_dir else source.parent / "images"
    is_csv = source.suffix.lower() == ".csv"
    records, skipped, seen = [], [], set()
    scanned = 0

    def consume(rows):
        nonlocal scanned
        for row in rows:
            if len(records) >= limit:
                break
            scanned += 1
            key = None
            try:
                if not isinstance(row, dict) or None in row:
                    raise ValueError("Malformed metadata row.")
                raw_id = row.get("product_id") or row.get("id") or row.get("sku")
                if raw_id is None or not str(raw_id).strip():
                    raise ValueError("Missing product ID.")
                raw_id = str(raw_id).strip()
                key = f"fashion:{raw_id}" if is_csv else raw_id
                if key in seen:
                    raise ValueError("Duplicate product ID.")
                seen.add(key)
                values = []
                for field in ("productDisplayName", "name", "description", "category", "masterCategory",
                              "subCategory", "articleType", "baseColour", "color", "gender", "season", "usage"):
                    value = str(row.get(field) or "").strip()
                    if value and value not in values:
                        values.append(value)
                if not values:
                    raise ValueError("Incomplete metadata: no name or descriptive fields.")
                explicit = row.get("image_path") or row.get("image") or row.get("filename")
                if explicit:
                    relative = Path(str(explicit))
                    choices = [relative] if relative.is_absolute() else [source.parent / relative, images / relative]
                else:
                    if Path(raw_id).name != raw_id or raw_id in (".", ".."):
                        raise ValueError("Invalid image identifier.")
                    choices = [images / f"{raw_id}{ext}" for ext in (".jpg", ".jpeg", ".png")]
                path = next((candidate.resolve() for candidate in choices if candidate.is_file()), None)
                if path is None:
                    raise ValueError("Missing image; supply image_path or an images/<id>.jpg file.")
                validate_image(path)
                records.append({"product_id": key, "source_id": raw_id,
                                "name": str(row.get("productDisplayName") or row.get("name") or values[0]),
                                "description": "; ".join(values), "image_path": str(path),
                                "image_sha256": file_hash(path)})
            except (ValueError, OSError) as exc:
                skipped.append({"row": scanned, "product_id": key, "reason": str(exc)})

    if is_csv:
        with source.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError("Catalog CSV must have a header.")
            consume(reader)
    else:
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
        rows = payload.get("products") if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            raise ValueError("JSON catalog must be a product list or an object containing products.")
        consume(rows)
    catalog = {"schema_version": 1, "source_path": str(source), "source_sha256": file_hash(source),
               "image_dir": str(images), "limit": limit, "scanned": scanned,
               "subset_limit_reached": len(records) == limit,
               "products": records, "skipped": skipped, "fingerprint": fingerprint(records)}
    if output_path:
        write_json(output_path, catalog)
    return catalog


def validate_catalog(catalog):
    """Detect metadata edits, changed/missing images and manipulated row mappings."""
    try:
        records = catalog["products"]
        if catalog["schema_version"] != 1 or not records or fingerprint(records) != catalog["fingerprint"]:
            raise ValueError("Empty, corrupt or incompatible prepared catalog.")
        ids = [item["product_id"] for item in records]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate product IDs in prepared catalog.")
        if file_hash(catalog["source_path"]) != catalog["source_sha256"]:
            raise ValueError("Catalog source metadata changed.")
        for record in records:
            if file_hash(record["image_path"]) != record["image_sha256"]:
                raise ValueError(f"Catalog image changed: {record['product_id']}")
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise ValueError(f"Catalog is stale or invalid; rerun prepare and build. {exc}") from exc
    return records
