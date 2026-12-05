"""Streamlit UI for the Indian-Law RAG Hallucination Checker (Gemini API)."""

import os
from pathlib import Path
import streamlit as st
from src.retriever import BM25Retriever
from src.generator import generate_answer
from src.checker import verify_answer

st.set_page_config(page_title="Indian-Law RAG Hallucination Checker", layout="wide")

st.title("Indian-Law RAG Hallucination Checker")
st.warning(
    "**Research & Educational Prototype Only — Not Legal Advice.** "
    "Corpus covers 855 Central Acts from `kanoonhq/open-laws` matched against the Central Acts catalog "
    "(cutoff: **September 2026**). Claims are verified strictly against retrieved passages."
)

with st.sidebar:
    st.header("Gemini Configuration")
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
    if api_key:
        os.environ["GEMINI_API_KEY"] = api_key
        os.environ["LLM_PROVIDER"] = "gemini"
        os.environ["GEMINI_MODEL"] = model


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


retriever = load_retriever()
question = st.text_input(
    "Ask an Indian Central Law question:",
    placeholder="e.g., What is the time limit for filing an appeal under Section 19 of the RTI Act, 2005?",
)

if st.button("Run RAG + Verify Claims", type="primary") and question.strip():
    if not os.getenv("GEMINI_API_KEY"):
        st.error("Please enter your GEMINI_API_KEY in the sidebar.")
        st.stop()

    with st.spinner("Retrieving relevant statutory sections..."):
        passages = retriever.search(question, top_k=top_k)

    with st.spinner("Generating cited answer with Gemini..."):
        answer = generate_answer(question, passages)

    with st.spinner("Verifying atomic claims against retrieved passages..."):
        verification = verify_answer(answer, passages)

    overall = verification.get("overall_status", "UNKNOWN")
    if overall == "HAS_CONTRADICTION":
        st.error("⚠️ **Contradiction Detected:** One or more claims conflict with the retrieved statutory text.")
    elif overall == "HAS_UNSUPPORTED":
        st.warning("⚠️ **Unsupported Claim(s):** Some claims could not be verified from the retrieved passages.")
    elif overall == "ABSTAINED":
        st.info("ℹ️ **Abstained:** Retrieved passages do not contain enough evidence to answer.")
    elif overall == "VERIFIED":
        st.success("✅ **Verified:** All checked claims are supported by the retrieved passages.")

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.subheader("Generated Answer")
        st.write(answer)

        st.subheader("Claim-Level Verification")
        for idx, c in enumerate(verification.get("claims", []), start=1):
            label = c.get("label", "NOT_SUPPORTED")
            badge = {"SUPPORTED": "🟢", "CONTRADICTED": "🔴", "NOT_SUPPORTED": "🟡"}.get(label, "⚪")
            with st.container(border=True):
                st.markdown(f"**{badge} Claim {idx} — `{label}`**")
                st.write(c.get("claim_text", ""))
                if c.get("source_id"):
                    st.caption(f"Source: `{c['source_id']}`")
                if c.get("quote"):
                    st.caption(f"Quote: \"{c['quote']}\"")
                if c.get("reason"):
                    st.caption(f"Reason: {c['reason']}")

    with col2:
        st.subheader("Retrieved Statutory Passages")
        for p in passages:
            with st.expander(f"[{p['source_id']}] {p['act_name']} — {p['section_number']} (score={p['score']})"):
                st.caption(f"Status: {p.get('status', 'active')} | Split: {p.get('split', '')} | Cutoff: {p.get('corpus_cutoff', '')}")
                st.text(p["text"])
