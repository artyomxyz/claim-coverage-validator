"""Minimal Streamlit UI calling the Claim Coverage Validator REST API."""

import html
from pathlib import Path

import httpx
import streamlit as st

DATA_DIR = Path(__file__).parent / "data"
SAMPLES = {
    "Claim A — Rear-end collision": "claim_a.txt",
    "Claim B — DUI single-vehicle": "claim_b.txt",
    "Claim C — Zandvoort track day": "claim_c.txt",
}


def highlight(text: str, citations: list[dict]) -> str:
    merged: list[list[int]] = []
    for start, end in sorted((c["start"], c["end"]) for c in citations):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    out, cursor = [], 0
    for start, end in merged:
        out.append(html.escape(text[cursor:start]))
        out.append(f"<mark>{html.escape(text[start:end])}</mark>")
        cursor = end
    out.append(html.escape(text[cursor:]))
    return (
        "<pre style='white-space:pre-wrap;font-family:monospace;"
        "font-size:0.85rem;line-height:1.45;margin:0'>"
        f"{''.join(out)}</pre>"
    )


st.set_page_config(page_title="Claim Coverage Validator", layout="wide")
st.title("Claim Coverage Validator")

api_url = st.sidebar.text_input("API URL", "http://127.0.0.1:8000")
sample = st.sidebar.selectbox("Sample claim", list(SAMPLES))

col1, col2 = st.columns(2)
policy_text = col1.text_area(
    "Policy", (DATA_DIR / "policy.txt").read_text(), height=320
)
claim_text = col2.text_area(
    "Claim", (DATA_DIR / SAMPLES[sample]).read_text(), height=320, key=sample
)

if st.button("Validate Coverage", type="primary"):
    try:
        with (
            st.spinner("Validating..."),
            httpx.Client(base_url=api_url, timeout=120.0) as c,
        ):
            pol_id = (
                c.post("/policies", json={"content": policy_text})
                .raise_for_status()
                .json()["policy_id"]
            )
            clm_id = (
                c.post("/claims", json={"content": claim_text})
                .raise_for_status()
                .json()["claim_id"]
            )
            res = (
                c.post("/validate", json={"policy_id": pol_id, "claim_id": clm_id})
                .raise_for_status()
                .json()
            )
    except httpx.HTTPError as exc:
        st.error(f"API error: {exc}")
        st.stop()

    probs_text = "  ·  ".join(
        f"{k}: `{v:.2f}`" for k, v in res.get("probabilities", {}).items()
    )
    st.subheader(
        f"Decision: `{res['decision']}`  |  Confidence: `{res['confidence']:.2f}`"
    )
    if probs_text:
        st.caption(f"Class probabilities: {probs_text}")

    left, right = st.columns(2)
    citations = (
        res["evidence"]
        + res["applicable_coverage"]
        + res["applicable_exclusions"]
        + res["deductible"]
    )
    left.html(highlight(policy_text.strip(), citations))

    for label, items in [
        ("Coverage", res["applicable_coverage"]),
        ("Exclusions", res["applicable_exclusions"]),
        ("Deductible", res["deductible"]),
    ]:
        bullets = "\n".join(f"- {x['quote']}" for x in items) if items else "- None"
        right.markdown(f"**{label}:**\n{bullets}")
    for note in res["notes"]:
        right.info(note)

    with st.expander("Raw JSON"):
        st.json(res)
