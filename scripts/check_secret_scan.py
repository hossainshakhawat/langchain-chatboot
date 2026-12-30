"""CI secret-scan gate: read a ``detect-secrets scan`` JSON file, print file:line: type for each finding, fail.

Never prints a secret value or ``hashed_secret``. Exit codes: 0 no findings, 1 findings, 2 unreadable or unexpected
input (a gate that cannot read its input must not pass).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def report(scan: Any) -> tuple[int, str]:
    results = scan.get("results") if isinstance(scan, dict) else None
    if not isinstance(results, dict):
        return 2, "Secret scan: unexpected scan output (no 'results' mapping)."
    found: list[tuple[str, int, str]] = []
    for name, items in results.items():
        if not isinstance(items, list):
            return 2, f"Secret scan: unexpected scan output for {name}."
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("line_number"), int) or "type" not in item:
                return 2, f"Secret scan: unexpected finding format for {name}."
            found.append((str(name), item["line_number"], str(item["type"])))
    if not found:
        return 0, "Secret scan: no findings."
    found.sort()
    files = len({name for name, _, _ in found})
    lines = [f"Secret scan: {len(found)} finding(s) in {files} file(s) (values are never printed):"]
    lines += [f"{name}:{line}: {kind}" for name, line, kind in found]
    return 1, "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: check_secret_scan.py SCAN_JSON", file=sys.stderr)
        return 2
    try:
        scan = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"Secret scan: cannot read {argv[1]}: {type(exc).__name__}", file=sys.stderr)
        return 2
    code, text = report(scan)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
