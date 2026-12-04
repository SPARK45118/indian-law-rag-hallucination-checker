"""Build a RAGTruth-style Indian-law evaluation dataset (data/eval/ragtruth_indian_law.jsonl).

By default, runs retrieval over data/processed/corpus.jsonl and—if an LLM is
configured (GEMINI_API_KEY, OPENAI_API_KEY, or Ollama)—generates answers and
initial claim-level verification labels for human review/adjudication.
Pass --retrieval-only to generate the dataset skeleton offline without an LLM call.
"""

import argparse
import json
from pathlib import Path
from src.retriever import BM25Retriever

OUT_PATH = Path("data/eval/ragtruth_indian_law.jsonl")

STARTER_QUESTIONS = [
    {"id": "q01", "split": "train_pilot", "topic": "RTI Appeal", "question": "What is the time limit for filing a first appeal under Section 19 of the Right to Information Act, 2005?"},
    {"id": "q02", "split": "train_pilot", "topic": "RTI Exemptions", "question": "Under Section 8 of the Right to Information Act, 2005, when can personal information be disclosed?"},
    {"id": "q03", "split": "train_pilot", "topic": "IT Act Tampering", "question": "What is the punishment for tampering with computer source documents under the Information Technology Act, 2000?"},
    {"id": "q04", "split": "train_pilot", "topic": "Contract Competency", "question": "Who is competent to contract under Section 11 of the Indian Contract Act, 1872?"},
    {"id": "q05", "split": "train_pilot", "topic": "Arbitration Agreement", "question": "What are the essential requirements of an arbitration agreement under Section 7 of the Arbitration and Conciliation Act, 1996?"},
    {"id": "q06", "split": "train_pilot", "topic": "BNS Murder", "question": "What is the punishment for murder under Section 103 of the Bharatiya Nyaya Sanhita, 2023?"},
    {"id": "q07", "split": "held_out", "topic": "Limitation Condonation", "question": "When can a court extend the prescribed period for an appeal or application under Section 5 of the Limitation Act, 1963?"},
    {"id": "q08", "split": "held_out", "topic": "Specific Relief", "question": "Under Section 14 of the Specific Relief Act, 1963, which contracts cannot be specifically enforced?"},
    {"id": "q09", "split": "held_out", "topic": "Domestic Violence", "question": "What reliefs can a Magistrate grant under residence orders in the Protection of Women from Domestic Violence Act, 2005?"},
    {"id": "q10", "split": "train_pilot", "topic": "Abstention Test", "question": "What is the maximum GST penalty for late filing of cryptocurrency tax returns in 2027?"},
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM calls and populate retrieval context only")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    retriever = BM25Retriever()

    if not args.retrieval_only:
        from src.generator import generate_answer
        from src.checker import verify_answer

    records: list[dict] = []
    for item in STARTER_QUESTIONS:
        split_filter = "held_out" if item["split"] == "held_out" else None
        passages = retriever.search(item["question"], top_k=args.top_k, split=split_filter)

        retrieved_context = [
            {
                "source_id": p["source_id"],
                "act_name": p["act_name"],
                "section_number": p["section_number"],
                "text": p["text"],
                "score": p["score"],
            }
            for p in passages
        ]

        generated_answer = ""
        auto_verification = {"claims": [], "overall_status": "PENDING_GENERATION"}
        if not args.retrieval_only:
            generated_answer = generate_answer(item["question"], passages)
            auto_verification = verify_answer(generated_answer, passages)

        records.append({
            "id": item["id"],
            "split": item["split"],
            "topic": item["topic"],
            "question": item["question"],
            "retrieved_context": retrieved_context,
            "generated_answer": generated_answer,
            "claims": auto_verification.get("claims", []),
            "overall_status": auto_verification.get("overall_status", ""),
            "human_adjudicated": False,
            "gold_evidence_ids": [],
            "metadata": {
                "corpus_cutoff": "2026-09",
                "source_dataset": "kanoonhq/open-laws",
            },
        })

    with OUT_PATH.open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Wrote {len(records)} RAGTruth-style records to {OUT_PATH}")


if __name__ == "__main__":
    main()
