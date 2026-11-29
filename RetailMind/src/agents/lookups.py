"""Read-only lookup services. Transaction history never substitutes for live stock/status."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from datetime import datetime
from pathlib import Path
from src.multimodal.catalog import file_hash

from .transactions import identifier, recorded_date


def snapshot_rows(path, kind):
    if path is None:
        return None
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size > 10_000_000:
        raise ValueError("Snapshot is missing or exceeds 10 MB.")
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        raise ValueError("Operational snapshots require CSV or a JSON list.")
    if not isinstance(rows, list) or len(rows) > 100000:
        raise ValueError("Invalid or oversized operational snapshot.")
    result = defaultdict(list)
    fingerprint = file_hash(path)
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError("Snapshot records must be objects.")
        key = identifier(row["stock_code" if kind == "inventory" else "invoice_id"])
        as_of = recorded_date(row["as_of"])
        item = {"as_of": as_of, "source_path": str(path), "source_sha256": fingerprint, "row": index, "is_live": False}
        if kind == "inventory":
            try:
                value = Decimal(str(row["on_hand"]))
            except (InvalidOperation, KeyError):
                raise ValueError("Snapshot on_hand is missing or invalid.") from None
            if not value.is_finite() or value != value.to_integral_value() or not 0 <= value <= 1_000_000_000:
                raise ValueError("Snapshot on_hand must be a nonnegative bounded integer.")
            item["on_hand"] = int(value)
        else:
            status = str(row["fulfillment_status"]).strip()
            if not status or len(status) > 64:
                raise ValueError("Invalid fulfillment status in supplied snapshot.")
            item["fulfillment_status"] = status
        result[key].append(item)
    return dict(result)


class LookupService:
    """Local staff/demo access; an optional host-supplied customer scope is not authentication."""
    def __init__(self, prepared=None, *, inventory_path=None, order_status_path=None, customer_scope=None, max_lines=20):
        if type(max_lines) is not int or not 1 <= max_lines <= 50:
            raise ValueError("max_lines must be 1–50.")
        self.prepared, self.max_lines = prepared, max_lines
        self.customer_scope = identifier(customer_scope) if customer_scope is not None else None
        self.orders, self.products = defaultdict(list), defaultdict(list)
        if prepared:
            for row in prepared["transactions"]:
                self.orders[row["invoice_id"]].append(row)
                self.products[row["stock_code"]].append(row)
        self.inventory = snapshot_rows(inventory_path, "inventory")
        self.fulfillment = snapshot_rows(order_status_path, "order")

    def _base(self):
        return {"access_mode": "local_staff_demo", "customer_scoped": self.customer_scope is not None,
                "data_scope": self.prepared["scope"] if self.prepared else {"status": "transaction_data_unavailable"},
                "source_label": self.prepared["source"]["label"] if self.prepared else None,
                "transaction_source": self.prepared["source"] if self.prepared else None}

    @staticmethod
    def _snapshot(mapping, key, field):
        if mapping is None:
            return {"status": "unavailable", "reason": f"No operational {field} source supplied; transactions do not establish it."}
        matches = mapping.get(key, [])
        if not matches:
            return {"status": "unavailable", "reason": "No matching record in supplied operational snapshot."}
        if len(matches) != 1:
            return {"status": "ambiguous", "reason": "Multiple snapshot records; no precedence was inferred."}
        return {"status": "recorded_snapshot", **matches[0], "notice": "Supplied as-of snapshot, not a live operational query."}

    def lookup_order(self, invoice_id):
        base = self._base()
        try:
            invoice_id = identifier(invoice_id)
        except ValueError as exc:
            return {**base, "status": "invalid_input", "reason": str(exc)}
        if self.prepared is None or not self.prepared["transactions"]:
            return {**base, "status": "data_unavailable", "invoice_id": invoice_id}
        rows = self.orders.get(invoice_id, [])
        if not rows:
            return {**base, "status": "not_found", "invoice_id": invoice_id, "notice": "Not found in the loaded transaction scope."}
        if self.customer_scope is not None and any(row["customer_id"] != self.customer_scope for row in rows):
            return {**base, "status": "access_denied", "reason": "Order is outside the host-provided customer scope or ownership is unknown."}
        groups = {(row["customer_id"], row["invoice_date"]) for row in rows}
        if len(groups) != 1:
            return {**base, "status": "ambiguous", "invoice_id": invoice_id,
                    "reason": "Invoice ID has multiple customer/date groups; staff review is required."}
        amounts = defaultdict(Decimal)
        for row in rows:
            amounts[row["currency"] or "unspecified"] += Decimal(row["line_amount"])
        visible = [{key: value for key, value in row.items() if key != "customer_id"} for row in rows[:self.max_lines]]
        return {**base, "status": "found", "invoice_id": invoice_id, "line_items": visible,
                "recorded_invoice_date": rows[0]["invoice_date"], "line_count": len(rows), "returned_lines": len(visible),
                "line_items_truncated": len(rows) > len(visible), "recorded_amounts_by_currency": {k: str(v) for k, v in amounts.items()},
                "contains_cancellation_indicator": any(row["cancellation_indicator"] for row in rows),
                "contains_negative_quantity": any(row["negative_quantity"] for row in rows),
                "fulfillment": self._snapshot(self.fulfillment, invoice_id, "fulfillment status")}

    def lookup_inventory(self, stock_code):
        base = self._base()
        try:
            stock_code = identifier(stock_code)
        except ValueError as exc:
            return {**base, "status": "invalid_input", "reason": str(exc)}
        rows = self.products.get(stock_code, [])
        if self.customer_scope is not None:
            rows = [row for row in rows if row["customer_id"] == self.customer_scope]
        inventory = self._snapshot(self.inventory, stock_code, "inventory")
        if not rows and inventory["status"] != "recorded_snapshot":
            status = "data_unavailable" if self.prepared is None and self.inventory is None else "not_found"
            if inventory["status"] == "ambiguous":
                status = "ambiguous"
            return {**base, "status": status, "stock_code": stock_code, "inventory": inventory}
        summary = {"status": "available" if rows else "unavailable", "transaction_rows": len(rows),
                   "positive_quantity_total": sum(row["quantity"] for row in rows if row["quantity"] > 0),
                   "negative_quantity_total": sum(row["quantity"] for row in rows if row["quantity"] < 0),
                   "notice": "Historical quantities in loaded rows; not stock balance or current availability."}
        if rows:
            try:
                dates = [datetime.fromisoformat(row["invoice_date"]) for row in rows]
                summary["recorded_date_range"] = [min(dates).isoformat(), max(dates).isoformat()]
            except TypeError:
                summary["recorded_date_range"] = None
                summary["date_range_notice"] = "Mixed naive/timezone-aware dates; no common range was inferred."
        return {**base, "status": "found", "stock_code": stock_code, "inventory": inventory, "historical_transactions": summary}
