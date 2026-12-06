"""Gate for SUBMISSION.md: word budget, template headings, and number provenance.

Every number written in SUBMISSION.md must be found in a file under reports/ (matching at the
precision written, as a plain value or as a percentage), or be on the short structural allow-list
(section numbers, INV/P ids, versions, scenario constants stated in the problem).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
NUM = re.compile(r"(?<![\w.])(\d[\d,]*\.?\d*)(%?)")
HEADINGS = [
    "1. Problem Definition",
    "2. Solution Approach with use case",
    "3. User Interface Design (Streamlit dashboard + API; describe screens)",
    "4. System Architecture & Technical Approach",
    "5. Invariants, Concurrency & Edge Conditions",
    "6. Empirical Benchmarks & Performance Metrics",
    "7. Trade-Off Analysis & Scalability Limits",
    "8. AI Assistance Audit Log (Mandatory)",
]
# Each header field is either still a placeholder or already filled in by the author.
PLACEHOLDERS = {
    "<ROLL_NUMBER>": "Institution & Roll Identifier:",
    "<REPO_URL>": "GitHub Repository Link:",
    "<FROZEN_SHA>": "Target Commit Hash:",
}
# Not measurements: the problem statement's scenario ("10x", "1M calls/day"), version strings.
STRUCTURAL = {"1M", "10", "3.11.18", "1", "2", "3", "4", "5", "6", "7", "8", "12", "14"}
NAMED = re.compile(r"(INV-\d+(\.\.INV-\d+)?|P\d\d|/v1/|\d+\.\s|SHA-256|(?:Opus|Sonnet|Haiku|Fable) \d+(?:\.\d+)?)")


def report_numbers() -> list[float]:
    vals: list[float] = []
    # Only the committed result files count; raw junit/coverage dumps are build noise that
    # would let almost any number "trace" to something.
    committed = ("benchmarks", "semantic_eval", "test_summary", "run_summary")
    for f in (ROOT / "reports").iterdir():
        if f.suffix in {".md", ".json"} and f.stem in committed:
            for m in re.finditer(r"-?\d[\d,]*\.?\d*(?:e-?\d+)?", f.read_text(encoding="utf-8")):
                try:
                    vals.append(float(m.group().replace(",", "")))
                except ValueError:
                    pass
    return vals


def main() -> int:
    ok = True
    words = len(TEXT.split())
    print(f"words: {words}")
    ok &= words <= 800
    for h in HEADINGS:
        if h not in TEXT:
            print(f"MISSING heading: {h}")
            ok = False
    for p, label in PLACEHOLDERS.items():
        line = next((x for x in TEXT.splitlines() if x.startswith(label)), "")
        if not line or (p not in line and not line[len(label) :].strip(" |")):
            print(f"MISSING placeholder or value: {p} ({label})")
            ok = False
    vals = report_numbers()
    body = NAMED.sub(" ", TEXT.split("1. Problem Definition", 1)[1])
    bad = []
    for m in NUM.finditer(body):
        raw, pct = m.group(1).rstrip(".").replace(",", ""), m.group(2)
        if raw in STRUCTURAL:
            continue
        dec = len(raw.split(".")[1]) if "." in raw else 0
        n = float(raw)
        hit = any(round(v * (100 if pct else 1), dec) == n for v in vals)
        hit = hit or any(round(v, dec) == n for v in vals)  # e.g. '95% CI' = 95 in the report
        if not hit:
            bad.append(raw + pct)
    if bad:
        print("numbers not traceable to reports/:", bad)
        ok = False
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
