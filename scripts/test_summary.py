"""Turn pytest's junit.xml + coverage.json into reports/test_summary.json (and .md).

pytest --junitxml=reports/junit.xml --cov --cov-report=json:reports/coverage.json
python scripts/test_summary.py
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

R = Path("reports")
INV_NAMES = {
    1: "Total coverage", 2: "Idempotency", 3: "Order independence", 4: "Determinism",
    5: "No false negatives (CRITICAL)", 6: "Monotonic severity", 7: "Fail-closed",
    8: "LLM cannot override rules", 9: "Audit integrity", 10: "Evidence validity",
    11: "Bounded state", 12: "Masked PII not flagged",
}  # fmt: skip

root = ET.parse(R / "junit.xml").getroot()
by_inv: dict[int, dict[str, int]] = defaultdict(lambda: {"passed": 0, "failed": 0})
total = failed = skipped = 0
for case in root.iter("testcase"):
    total += 1
    bad = case.find("failure") is not None or case.find("error") is not None
    skipped += case.find("skipped") is not None
    failed += bad
    # A test function named test_invNN_* counts for INV-NN (INV-2/3 share a file); otherwise
    # fall back to the module name test_invNN_*.
    m = re.search(r"test_inv(\d\d)", case.get("name", "")) or re.search(
        r"test_inv(\d\d)", case.get("classname", "")
    )
    if m:
        by_inv[int(m.group(1))]["failed" if bad else "passed"] += 1
cov = json.loads((R / "coverage.json").read_text())["totals"]
summary = {
    "tests": total,
    "failed": failed,
    "skipped": skipped,
    "line_coverage_percent": round(cov["percent_covered"], 1),
    "invariants": {
        f"INV-{i}": {"name": INV_NAMES[i], **by_inv.get(i, {"passed": 0, "failed": 0}),
                     "status": "PASS" if by_inv[i]["passed"] and not by_inv[i]["failed"] else "FAIL"}
        for i in range(1, 13)
    },
}  # fmt: skip
(R / "test_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
lines = [f"# Test summary\n\n{total} tests, {failed} failed, {skipped} skipped; line coverage {summary['line_coverage_percent']}% (branch coverage on).\n",
         "| invariant | name | tests | result |", "|---|---|---|---|"]  # fmt: skip
for k, v in summary["invariants"].items():
    lines.append(f"| {k} | {v['name']} | {v['passed'] + v['failed']} | {v['status']} |")
(R / "test_summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
