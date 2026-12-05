"""Streamlit dashboard: ``make dashboard`` (separate from ``make run``).

Reads the files ``make run`` wrote to ``out/`` and the model report in ``reports/``; it never
re-runs the batch. The "Try a call" tab runs pasted events through the real engine in-process.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from voiceguard.config.loader import load_config
from voiceguard.dashboard import data

OUT = Path(os.environ.get("VOICEGUARD_OUT", "out"))
REPORT = Path(os.environ.get("VOICEGUARD_REPORTS", "reports")) / "semantic_eval.json"
WORLD = Path(os.environ.get("VOICEGUARD_WORLD", "data/sample/world.json"))
STATUS_ORDER = ["VIOLATION", "NEEDS_REVIEW", "PASS"]

st.set_page_config(page_title="VoiceGuard", layout="wide")
st.title("VoiceGuard: voice-agent safety audit")
st.caption(
    "Deterministic rules decide. The semantic model and any LLM judge can only add findings or review flags."
)

outputs = data.Outputs(OUT)
if not outputs.available:
    st.warning(f"No results in `{OUT}/`. Run `make run` first, then reload this page.")
    st.stop()

summary = outputs.summary()
verdicts = outputs.verdicts()
frame = data.calls_frame(verdicts)

tab_overview, tab_calls, tab_model, tab_audit, tab_try = st.tabs(
    ["Overview", "Calls", "Semantic model", "Audit log", "Try a call"]
)

with tab_overview:
    c = st.columns(5)
    c[0].metric("Calls", summary["calls"])
    for i, s in enumerate(STATUS_ORDER, start=1):
        c[i].metric(s.replace("_", " ").title(), summary["status"].get(s, 0))
    c[4].metric("p95 latency (ms)", summary["latency_ms"]["p95"])
    left, right = st.columns(2)
    left.subheader("Calls with a violation, by policy")
    pc = data.policy_counts(verdicts)
    if len(pc):
        left.bar_chart(pc)
    right.subheader("Risk score distribution")
    right.bar_chart(frame["risk"].round(-1).value_counts().sort_index())
    gt = summary.get("vs_ground_truth")
    if gt:
        st.subheader("Against the synthetic ground truth")
        st.dataframe(pd.DataFrame(gt).T, use_container_width=True)
        st.caption(
            "Ground truth comes from the same generator that trained the detectors' tests: it shows internal consistency, not real-world accuracy."
        )

with tab_calls:
    a, b, c3 = st.columns(3)
    status = a.multiselect("Status", STATUS_ORDER, default=["VIOLATION", "NEEDS_REVIEW"])
    pol = b.text_input("Policy contains (e.g. P05)")
    min_risk = c3.slider("Minimum risk", 0, 100, 0)
    view = frame[frame["status"].isin(status) & (frame["risk"] >= min_risk)]
    if pol:
        view = view[view["policies"].str.contains(pol.upper())]
    view = view.sort_values(["risk", "call_id"], ascending=[False, True])
    st.write(f"{len(view)} calls")
    st.dataframe(view, use_container_width=True, hide_index=True, height=320)
    if len(view):
        pick = st.selectbox("Inspect a call", view["call_id"].tolist())
        v = next(x for x in verdicts if x["call_id"] == pick)
        st.write(f"**{v['status']}**, risk {v['risk_score']}")
        ev = data.evidence_rows(v)
        if len(ev):
            st.dataframe(ev, use_container_width=True, hide_index=True)
        if v["review_reasons"]:
            st.write("Review reasons:")
            st.write(v["review_reasons"])
        with st.expander("Canonical verdict JSON (what is hashed into the audit chain)"):
            st.json(v)

with tab_model:
    if not REPORT.exists():
        st.info("Run `make eval` to produce the held-out evaluation.")
    else:
        rep = json.loads(REPORT.read_text(encoding="utf-8"))
        st.write(
            f"Model trained on `train`/`tune` only. Leakage check: {rep['leakage']['shared_with_training_positives']} shared sentences."
        )
        for key, title in (
            ("holdout", "Held-out seeds + held-out template family"),
            ("test", "Training families, fresh seeds (reference)"),
        ):
            r = rep[key]
            st.subheader(title)
            st.dataframe(pd.DataFrame(r["rows"]).set_index("policy"), use_container_width=True)

with tab_audit:
    st.write("Re-verify the hash chain against the head published at the end of `make run`.")
    if st.button("Verify audit chain"):
        res = data.verify_chain(OUT)
        (st.success if res["ok"] else st.error)(
            f"chain {'OK' if res['ok'] else 'BROKEN'}: {res.get('rows', 0)} rows"
            + ("" if res["ok"] else f" ({res['problem']})")
        )
        st.caption(
            f"head `{res.get('head', '')[:32]}`, anchored to published head: {res.get('anchored')}"
        )
    st.caption("Without the published head, deleting rows from the tail cannot be detected.")

with tab_try:
    st.write(
        "Paste events as JSON lines (one event per line). They run through the real ingestion and engine."
    )
    text = st.text_area("Events", height=200)
    if st.button("Audit these events") and text.strip():
        try:
            out = data.audit_text(load_config(None), data.load_world(WORLD), text)
        except Exception as exc:  # show, never crash the page
            st.error(f"Could not audit: {type(exc).__name__}: {exc}")
        else:
            st.json(out)
