"""Bounded CSV/XLSX preparation without inventing fulfillment or inventory fields."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from src.multimodal.catalog import file_hash, write_json
from src.rag.corpus import bounded_int

ALIASES = {
    "invoice_id": ("invoice", "invoiceno", "invoiceid"), "stock_code": ("stockcode", "stockid"),
    "description": ("description",), "quantity": ("quantity",),
    "invoice_date": ("invoicedate",), "unit_price": ("price", "unitprice"),
    "customer_id": ("customerid",), "currency": ("currency",),
}


def identifier(value):
    """Strings retain zeros/case; numeric Excel IDs must be exact integral values."""
    if isinstance(value, bool) or value is None:
        raise ValueError("Missing or invalid identifier.")
    if isinstance(value, (int, float)):
        if not math.isfinite(value) or int(value) != value or abs(value) > 2**53:
            raise ValueError("Numeric identifier is not an exactly representable integer.")
        value = str(int(value))
    if not isinstance(value, str):
        raise ValueError("Identifier must be text or an integral spreadsheet cell.")
    value = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._/-]{0,63}", value):
        raise ValueError("Identifier must contain 1–64 supported characters.")
    return value


def recorded_date(value):
    if isinstance(value, datetime):
        return value.isoformat()
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing or invalid recorded date.")
    text = value.strip()
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).isoformat()
    except ValueError:
        # UCI workbook export convention: day/month/year. Ambiguous US dates are not auto-guessed.
        for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y"):
            try:
                return datetime.strptime(text, fmt).isoformat()
            except ValueError:
                pass
    raise ValueError("Date must be ISO or the documented day/month/year export format.")


def money(value):
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        raise ValueError("Invalid unit price.") from None
    if not number.is_finite() or not 0 <= number <= 1_000_000_000:
        raise ValueError("Unit price must be finite and nonnegative.")
    return number


def _rows(path, sheets=None):
    if path.suffix.lower() == ".csv":
        if sheets:
            raise ValueError("Sheet selection applies only to XLSX inputs.")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError("Transaction CSV has no header.")
            for row_number, row in enumerate(reader, 2):
                yield "CSV", row_number, row
    elif path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            names = list(sheets) if sheets else book.sheetnames
            if not names or len(names) > 20 or len(set(names)) != len(names) or any(name not in book.sheetnames for name in names):
                raise ValueError("Choose 1–20 distinct existing workbook sheets.")
            for name in names:
                stream = book[name].iter_rows()
                headers = [str(cell.value or "").strip() for cell in next(stream, [])]
                if not headers or len(headers) != len(set(headers)):
                    raise ValueError(f"Sheet {name} has empty/duplicate headers.")
                for row_number, cells in enumerate(stream, 2):
                    values = []
                    for cell in cells:
                        value = cell.value
                        # Restore explicitly displayed zero padding; absent padding cannot be reconstructed.
                        if isinstance(value, (int, float)) and not isinstance(value, bool) and re.fullmatch(r"0+", cell.number_format or ""):
                            value = str(int(value)).zfill(len(cell.number_format)) if math.isfinite(value) and int(value) == value else value
                        values.append(value)
                    yield name, row_number, dict(zip(headers, values))
        finally:
            book.close()
    else:
        raise ValueError("Transactions require .csv or .xlsx; convert older .xls files explicitly.")


def prepare_transactions(source, *, sheets=None, limit=10000, currency=None, label="user_supplied", output=None):
    bounded_int(limit, "limit", 1, 100000)
    if currency is not None and not re.fullmatch(r"[A-Z]{3}", currency):
        raise ValueError("currency must be an explicitly supplied three-letter uppercase code.")
    path = Path(source).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Transaction file not found: {path}. Supply a local Online Retail II CSV/XLSX; no dataset is downloaded.")
    if path.stat().st_size > 100_000_000:
        raise ValueError("Input exceeds the 100 MB source limit.")
    source_hash = file_hash(path)
    records, skipped, reasons, seen = [], [], Counter(), set()
    warnings = Counter()
    scanned, limited = 0, False
    stream = _rows(path, sheets)
    try:
        for sheet, row_number, row in stream:
            if scanned >= limit:
                limited = True
                break
            scanned += 1
            try:
                if None in row:
                    raise ValueError("Malformed CSV row.")
                normalized = {re.sub(r"[^a-z0-9]", "", str(key).lower()): value for key, value in row.items()}
                fields = {key: next((normalized[alias] for alias in aliases if alias in normalized), None) for key, aliases in ALIASES.items()}
                invoice_id, stock_code = identifier(fields["invoice_id"]), identifier(fields["stock_code"])
                try:
                    quantity = Decimal(str(fields["quantity"]))
                except InvalidOperation:
                    raise ValueError("Invalid quantity.") from None
                if not quantity.is_finite() or quantity != quantity.to_integral_value() or not -1_000_000 <= quantity <= 1_000_000 or quantity == 0:
                    raise ValueError("Quantity must be a nonzero bounded integer.")
                price = money(fields["unit_price"])
                date = recorded_date(fields["invoice_date"])
                customer = identifier(fields["customer_id"]) if fields["customer_id"] is not None and str(fields["customer_id"]).strip() else None
                if customer is None:
                    warnings["missing_customer_id"] += 1
                row_currency = str(fields["currency"] or currency or "").strip() or None
                if row_currency and not re.fullmatch(r"[A-Z]{3}", row_currency):
                    raise ValueError("Invalid currency code.")
                record = {"invoice_id": invoice_id, "stock_code": stock_code,
                          "description": str(fields["description"] or "")[:256], "quantity": int(quantity),
                          "unit_price": str(price), "line_amount": str(price * quantity), "currency": row_currency,
                          "invoice_date": date, "customer_id": customer,
                          "cancellation_indicator": invoice_id.lower().startswith("c"), "negative_quantity": quantity < 0}
                signature = json.dumps(record, sort_keys=True)
                if signature in seen:
                    raise ValueError("Exact duplicate normalized transaction row excluded.")
                seen.add(signature)
                record["provenance"] = {"source_path": str(path), "sheet": sheet, "row": row_number,
                    "line_id": hashlib.sha256(f"{path}|{sheet}|{row_number}".encode()).hexdigest()}
                records.append(record)
            except (ValueError, TypeError, InvalidOperation) as exc:
                reasons[str(exc)] += 1
                if len(skipped) < 200:
                    skipped.append({"sheet": sheet, "row": row_number, "reason": str(exc)})
    finally:
        stream.close()
    if file_hash(path) != source_hash:
        raise ValueError("Transaction source changed during preparation; rerun it.")
    payload = {"schema_version": 1, "source": {"path": str(path), "sha256": source_hash, "label": label},
               "preparation": {"currency_default": currency, "date_convention": "ISO or day/month/year",
                               "duplicate_policy": "exclude exact normalized transaction duplicates"},
               "scope": {"scanned": scanned, "row_limit": limit, "subset_limited": limited, "selected_sheets": sheets,
                         "notice": "Matches and summaries cover only loaded rows/sheets, not live operations."},
               "report": {"accepted": len(records), "skipped_count": sum(reasons.values()), "reasons": dict(reasons),
                          "skipped_examples": skipped, "warnings": dict(warnings)}, "transactions": records}
    payload["records_sha256"] = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    if output:
        write_json(output, payload)
    return payload


def load_prepared(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not isinstance(payload.get("transactions"), list) or len(payload["transactions"]) > 100000:
        raise ValueError("Unsupported/corrupt prepared transactions; rerun prepare.")
    if file_hash(payload["source"]["path"]) != payload["source"]["sha256"]:
        raise ValueError("Transaction source changed; rerun prepare.")
    if hashlib.sha256(json.dumps(payload["transactions"], sort_keys=True).encode()).hexdigest() != payload["records_sha256"]:
        raise ValueError("Prepared transaction records changed or are corrupt; rerun prepare.")
    for row in payload["transactions"]:
        identifier(row["invoice_id"])
        identifier(row["stock_code"])
        recorded_date(row["invoice_date"])
        money(row["unit_price"])
        if type(row["quantity"]) is not int or not row["quantity"]:
            raise ValueError("Corrupt transaction quantity.")
    return payload
