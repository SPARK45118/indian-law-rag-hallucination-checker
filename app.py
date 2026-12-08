"""Streamlit UI for the Indian-Law RAG Hallucination Checker (Gemini API)."""

import html
import json
import os
from pathlib import Path
import pandas as pd
import streamlit as st
from src.retriever import BM25Retriever
from src.generator import generate_answer
from src.checker import verify_answer
from src.evaluate import EVAL_PATH, compute_metrics

st.set_page_config(
    page_title="Indian-Law RAG Hallucination Checker",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #111827;
    }
    h1 {
        font-weight: 700 !important;
        letter-spacing: -0.02em;
        color: #991B1B !important;
        border-bottom: 3px solid #DC2626;
        padding-bottom: 0.4rem;
    }
    h2, h3 {
        font-weight: 600 !important;
        color: #1F2937 !important;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }
    .claim-card {
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        color: #111827;
        font-size: 0.95rem;
        line-height: 1.55;
    }
    .claim-SUPPORTED { border-left: 5px solid #16A34A; }
    .claim-CONTRADICTED { border-left: 5px solid #DC2626; }
    .claim-NOT_SUPPORTED { border-left: 5px solid #D97706; }
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin-bottom: 0.35rem;
    }
    .badge-SUPPORTED { background: #DCFCE7; color: #166534; }
    .badge-CONTRADICTED { background: #FEE2E2; color: #991B1B; }
    .badge-NOT_SUPPORTED { background: #FEF3C7; color: #92400E; }
    .answer-box {
        border-radius: 10px;
        padding: 1.2rem 1.35rem;
        background-color: #FFFBFB;
        border: 1px solid #FECACA;
        border-left: 5px solid #DC2626;
        color: #111827;
        font-size: 1rem;
        line-height: 1.65;
        box-shadow: 0 1px 3px rgba(220, 38, 38, 0.06);
    }
    .meta-pill {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.74rem;
        background: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
        margin-right: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_QUESTIONS = {
    "RTI Appeal Deadline": "What is the time limit for filing a first appeal under Section 19 of the Right to Information Act, 2005?",
    "Specific Relief (Held-Out)": "Under Section 14 of the Specific Relief Act, 1963, which contracts cannot be specifically enforced?",
    "IT Act Sec 65": "What is the punishment for tampering with computer source documents under Section 65 of the Information Technology Act, 2000?",
    "Out-of-Scope Test": "What is the penalty for late filing of cryptocurrency GST returns in 2027?",
}

with st.sidebar:
    st.header("Configuration")
    server_key = os.getenv("GEMINI_API_KEY", "")
    if not server_key and "GEMINI_API_KEY" in st.secrets:
        server_key = st.secrets["GEMINI_API_KEY"]

    if server_key:
        st.success("Gemini API key loaded from server secrets.")
        custom_key = st.text_input("Override GEMINI_API_KEY (optional)", value="", type="password")
        api_key = custom_key.strip() or server_key
    else:
        api_key = st.text_input("GEMINI_API_KEY", value="", type="password").strip()

    model = st.selectbox("Gemini Model", ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.5-pro"], index=0)
    top_k = st.slider("Retrieved Passages (top-k)", min_value=2, max_value=8, value=4)
    split_choice = st.selectbox("Corpus Split Filter", ["All Acts", "train_pilot", "held_out"], index=0)

    if api_key:
        os.environ["GEMINI_API_KEY"] = api_key
        os.environ["LLM_PROVIDER"] = "gemini"
        os.environ["GEMINI_MODEL"] = model

    st.divider()
    st.subheader("Corpus & Method")
    st.markdown(
        "- **Corpus:** 855 Central Acts (`kanoonhq/open-laws`)\n"
        "- **Chunks:** 39,386 structure-aware sections\n"
        "- **Cutoff:** September 2026\n"
        "- **Verifier:** RAGTruth-style 3-label check (`SUPPORTED`, `CONTRADICTED`, `NOT_SUPPORTED`)"
    )


def ensure_corpus() -> None:
    """Download kanoonhq/open-laws parquet files and build corpus.jsonl on first cloud boot."""
    corpus_path = Path("data/processed/corpus.jsonl")
    if corpus_path.exists():
        return
    from huggingface_hub import hf_hub_download
    from src.build_corpus import main as build_corpus_main

    raw_dir = Path("data/raw/open_laws")
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("indian_central_acts.parquet", "indian_central_act_sections.parquet"):
        target = raw_dir / fname
        if not target.exists():
            hf_hub_download(
                repo_id="kanoonhq/open-laws",
                filename=fname,
                repo_type="dataset",
                local_dir=str(raw_dir),
            )
    build_corpus_main()


@st.cache_resource
def load_retriever() -> BM25Retriever:
    ensure_corpus()
    return BM25Retriever()


st.title("Indian-Law RAG Hallucination Checker")
st.caption(
    "Research & Educational Prototype — Not Legal Advice. "
    "Answers are generated strictly from retrieved Indian Central Acts (cutoff: September 2026) "
    "and verified claim-by-claim in a separate pass."
)

if "question_input" not in st.session_state:
    st.session_state.question_input = ""

tab_ask, tab_eval = st.tabs(["Ask & Verify", "Evaluation Metrics"])

with tab_ask:
    st.markdown("**Quick sample queries:**")
    btn_cols = st.columns(len(SAMPLE_QUESTIONS))
    for col, (label, q_text) in zip(btn_cols, SAMPLE_QUESTIONS.items()):
        if col.button(label, use_container_width=True):
            st.session_state.question_input = q_text

    question = st.text_input(
        "Ask an Indian Central Law question:",
        key="question_input",
        placeholder="e.g., What is the time limit for filing an appeal under Section 19 of the RTI Act, 2005?",
    )

    run_clicked = st.button("Run RAG + Verify Claims", type="primary")

    retriever = load_retriever()

    if run_clicked and question.strip():
        if not os.getenv("GEMINI_API_KEY"):
            st.error("Please enter your GEMINI_API_KEY in the sidebar.")
            st.stop()

        split_arg = None if split_choice == "All Acts" else split_choice

        with st.spinner("Retrieving relevant statutory sections..."):
            passages = retriever.search(question, top_k=top_k, split=split_arg)

        with st.spinner("Generating cited answer with Gemini..."):
            answer = generate_answer(question, passages)

        with st.spinner("Verifying atomic claims against retrieved passages..."):
            verification = verify_answer(answer, passages)

        claims = verification.get("claims", [])
        overall = verification.get("overall_status", "UNKNOWN")
        supported_cnt = sum(1 for c in claims if c.get("label") == "SUPPORTED")
        flagged_cnt = sum(1 for c in claims if c.get("label") in ("CONTRADICTED", "NOT_SUPPORTED"))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Overall Status", overall)
        m2.metric("Supported Claims", supported_cnt)
        m3.metric("Flagged Claims", flagged_cnt)
        m4.metric("Passages Retrieved", len(passages))

        if overall == "HAS_CONTRADICTION":
            st.error("⚠️ **Contradiction Detected:** One or more claims conflict with the retrieved statutory text.")
        elif overall == "HAS_UNSUPPORTED":
            st.warning("⚠️ **Unsupported Claim(s):** Some claims could not be verified from the retrieved passages.")
        elif overall == "ABSTAINED":
            st.info("ℹ️ **Abstained:** Retrieved passages do not contain enough evidence to answer.")
        elif overall == "VERIFIED":
            st.success("✅ **Verified:** All checked claims are supported by the retrieved passages.")

        col1, col2 = st.columns([1.25, 1], gap="large")
        with col1:
            st.subheader("Generated Answer")
            st.markdown(f"<div class='answer-box'>{answer}</div>", unsafe_allow_html=True)

            st.subheader("Claim-Level Verification")
            if not claims:
                st.info("No factual claims extracted (system abstained).")
            for idx, c in enumerate(claims, start=1):
                label = c.get("label", "NOT_SUPPORTED")
                if label not in ("SUPPORTED", "CONTRADICTED", "NOT_SUPPORTED"):
                    label = "NOT_SUPPORTED"
                quote_html = f"<div style='margin-top:6px;font-size:0.85rem;'><b>Quote:</b> \"{html.escape(c['quote'])}\"</div>" if c.get("quote") else ""
                source_html = f"<span class='meta-pill'>Source: {html.escape(c['source_id'])}</span>" if c.get("source_id") else ""
                reason_html = f"<div style='margin-top:4px;font-size:0.85rem;'><b>Reason:</b> {html.escape(c['reason'])}</div>" if c.get("reason") else ""
                claim_html = html.escape(c.get("claim_text", ""))

                card_html = (
                    f"<div class='claim-card claim-{label}'>"
                    f"<span class='badge badge-{label}'>Claim {idx} · {label}</span> "
                    f"{source_html}"
                    f"<div style='margin-top:4px;'>{claim_html}</div>"
                    f"{quote_html}{reason_html}"
                    f"</div>"
                )
                st.markdown(card_html, unsafe_allow_html=True)

        with col2:
            st.subheader("Retrieved Statutory Passages")
            for p in passages:
                title_lbl = f"[{p['source_id']}] {p['act_name']} — {p['section_number']} (score={p['score']})"
                with st.expander(title_lbl, expanded=False):
                    st.markdown(
                        f"<span class='meta-pill'>Status: {p.get('status', 'active')}</span>"
                        f"<span class='meta-pill'>Split: {p.get('split', '')}</span>"
                        f"<span class='meta-pill'>Cutoff: {p.get('corpus_cutoff', '')}</span>",
                        unsafe_allow_html=True,
                    )
                    st.text(p["text"])

with tab_eval:
    st.subheader("Phase 5 Benchmark Evaluation (`data/eval/ragtruth_indian_law.jsonl`)")
    if not EVAL_PATH.exists():
        st.warning(f"Evaluation file not found at `{EVAL_PATH}`.")
    else:
        records = [json.loads(line) for line in EVAL_PATH.open("r", encoding="utf-8") if line.strip()]
        eval_split = st.radio("Dataset Split", ["all", "train_pilot", "held_out"], horizontal=True)
        subset = records if eval_split == "all" else [r for r in records if r.get("split") == eval_split]
        metrics = compute_metrics(subset)

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Examples", metrics.get("examples", 0))
        e2.metric("Citation Rate", f"{metrics.get('citation_attachment_rate', 0.0):.1%}")
        far = metrics.get("false_alarm_rate")
        e3.metric("False-Alarm Rate", f"{far:.1%}" if far is not None else "N/A")
        abst = metrics.get("abstention_accuracy")
        e4.metric("Abstention Accuracy", f"{abst:.1%}" if abst is not None else "N/A")

        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            st.markdown("**Predicted Claim Distribution**")
            dist = metrics.get("predicted_claim_distribution", {})
            if dist:
                dist_df = pd.DataFrame([{"Label": k, "Count": v} for k, v in dist.items()])
                st.bar_chart(dist_df.set_index("Label"))
            else:
                st.info("No predicted claims in this split.")

        with c_right:
            st.markdown("**Per-Label Precision, Recall & F1**")
            prf = metrics.get("per_label_prf")
            if isinstance(prf, dict):
                prf_df = pd.DataFrame([
                    {"Label": lbl, "Precision": vals["precision"], "Recall": vals["recall"], "F1": vals["f1"]}
                    for lbl, vals in prf.items()
                ])
                st.dataframe(prf_df, use_container_width=True, hide_index=True)
            else:
                st.info(
                    "No `gold_claims` adjudicated yet in `data/eval/ragtruth_indian_law.jsonl`. "
                    "Add `gold_claims` to benchmark rows to compute Precision, Recall, F1, and False-Alarm Rate."
                )

        st.markdown("**Benchmark Examples**")
        rows_df = pd.DataFrame([
            {
                "ID": r.get("id", ""),
                "Split": r.get("split", ""),
                "Topic": r.get("topic", ""),
                "Overall Status": r.get("overall_status", ""),
                "Predicted Claims": len(r.get("claims", [])),
                "Gold Claims": len(r.get("gold_claims", [])),
            }
            for r in subset
        ])
        st.dataframe(rows_df, use_container_width=True, hide_index=True)
