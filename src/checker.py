"""Separate atomic-claim hallucination verifier following the RAGTruth-inspired
baseline prompt from Indian_Law_RAG_Hallucination_Checker_Guide.pdf.
"""

import json
from src.generator import format_passages
from src.llm_client import call_llm

CHECKER_SYSTEM = """You are an evidence verifier. Use only the REFERENCE PASSAGES below.
For each factual or legal claim in the ANSWER, assign exactly one label:
- SUPPORTED: only if the passages directly entail the claim.
- CONTRADICTED: if the passages conflict with the claim.
- NOT_SUPPORTED: if the passages do not establish the claim either way.

Do not use outside knowledge. If a sentence combines multiple propositions, split it into separate atomic claims.
Return valid JSON with this exact schema:
{
  "claims": [
    {
      "claim_text": "exact atomic claim from the answer",
      "label": "SUPPORTED | CONTRADICTED | NOT_SUPPORTED",
      "quote": "supporting or contradicting quote from passages, or empty string",
      "source_id": "matching source_id from passages, or empty string",
      "reason": "brief evidence-based explanation"
    }
  ],
  "overall_status": "VERIFIED | HAS_UNSUPPORTED | HAS_CONTRADICTION | ABSTAINED"
}"""


def verify_answer(answer: str, passages: list[dict]) -> dict:
    """Verify each atomic claim in `answer` against `passages`."""
    context_text = format_passages(passages)
    prompt = f"REFERENCE PASSAGES:\n{context_text}\n\nANSWER:\n{answer}"
    raw = call_llm(prompt=prompt, system=CHECKER_SYSTEM, temperature=0.0, json_mode=True)
    return json.loads(raw)
