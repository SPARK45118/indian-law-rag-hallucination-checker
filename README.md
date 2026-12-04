# Indian-Law RAG Hallucination Checker

A retrieval-augmented legal question-answering prototype for Indian Central Laws with atomic-claim hallucination verification, adapted from **RAGTruth** (*Niu et al., ACL 2024*) and [Indian_Law_RAG_Hallucination_Checker_Guide.pdf](Indian_Law_RAG_Hallucination_Checker_Guide.pdf).

> **Disclaimer:** Research and educational prototype only — not legal advice. Claims are verified strictly against retrieved statutory passages (corpus cutoff: **September 2026**).

## Features
- **Central Acts Catalog (`src/build_central_acts_catalog.py`):** Parses the official Alphabetical List of Central Acts PDF (`active` / `spent` / `struck_down`) and cross-references it with `indian_laws_and_acts_v2.csv`.
- **Structure-Aware Legal Corpus (`src/build_corpus.py`):** Chunks `kanoonhq/open-laws` by `Act → Section → Subsection/Proviso` across 855 active Central Acts (39,386 chunks) with `train_pilot` and `held_out` splits.
- **Offline BM25 Retriever (`src/retriever.py`):** Fast Okapi BM25 retrieval with stable `source_id`s.
- **Cited Generator & Separate Claim Verifier (`src/generator.py`, `src/checker.py`):** Generates cited answers and verifies each atomic claim as `SUPPORTED`, `CONTRADICTED`, or `NOT_SUPPORTED` using **Gemini API** (`gemini-3.5-flash-lite`), OpenAI, or Ollama.
- **RAGTruth-Style Dataset & Evaluator (`src/build_ragtruth_dataset.py`, `src/evaluate.py`):** Generates and evaluates claim-level metrics split by `train_pilot` vs `held_out`.
- **Streamlit UI (`app.py`):** Interactive web interface showing answers, citations, claim verification cards, and warnings.

## Quick Start

```powershell
pip install -r requirements.txt
```

1. **Download `kanoonhq/open-laws` parquet files** into `data/raw/open_laws/` and build the corpus:
   ```powershell
   python -m src.build_corpus
   ```
2. **Run the Streamlit UI with your Gemini API key:**
   ```powershell
   $env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
   streamlit run app.py
   ```
3. **Generate / evaluate the RAGTruth-style dataset:**
   ```powershell
   python -m src.build_ragtruth_dataset
   python -m src.evaluate
   ```
