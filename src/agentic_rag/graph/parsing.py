"""Tolerant parsing of small-model output (AGENT: Tolerant parsers). Never raises."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

PLAN_KEYS = ("sub_questions", "subquestions", "sub-questions", "questions", "queries", "tasks", "plan")
ITEM_KEYS = ("question", "sub_question", "query", "text")
LINE = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*•])\s+(\S.*?)\s*$")
MAX_SCAN_CHARS = 20_000
MAX_CANDIDATES = 40


def clean_questions(items: Iterable[Any], cap: int) -> list[str]:
    """Strip, drop empty or non-string items, dedupe case-insensitively, cap."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        text = " ".join(item.split())
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
        if len(out) >= cap:
            break
    return out


def _items_from_json(value: Any) -> list[Any] | None:
    if isinstance(value, dict):
        for key in PLAN_KEYS:
            inner = value.get(key)
            if isinstance(inner, list):
                return _items_from_json(inner)
        return None
    if isinstance(value, list):
        items: list[Any] = []
        for entry in value:
            if isinstance(entry, dict):
                items.append(next((entry[k] for k in ITEM_KEYS if isinstance(entry.get(k), str)), None))
            else:
                items.append(entry)
        return items
    return None


def _json_candidates(raw: str) -> Iterable[Any]:
    decoder = json.JSONDecoder()
    tried = 0
    for match in re.finditer(r"[\[{]", raw):
        if tried >= MAX_CANDIDATES:
            return
        tried += 1
        try:
            value, _ = decoder.raw_decode(raw, match.start())
        except (ValueError, RecursionError):
            continue
        yield value


def parse_dispatch_plan(raw: str, *, question: str, max_subquestions: int) -> list[str] | None:
    """JSON object or array in prose or fences, else numbered or bulleted lines, else ``None``."""
    try:
        text = raw[:MAX_SCAN_CHARS]
        for value in _json_candidates(text):
            items = _items_from_json(value)
            cleaned = clean_questions(items or [], max_subquestions)
            if cleaned:
                return cleaned
        lines = [m.group(1) for line in text.splitlines() if (m := LINE.match(line))]
        cleaned = clean_questions(lines, max_subquestions)
        return cleaned or None
    except Exception:  # noqa: BLE001 - a parser must never take the query down
        return None
