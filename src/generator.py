"""Cited RAG answer generator strictly grounded in retrieved legal passages."""

from src.llm_client import call_llm

GENERATOR_SYSTEM = (
    "You are an Indian legal research assistant. Answer the user's question ONLY using "
    "the REFERENCE PASSAGES provided below. Do not use outside knowledge. "
    "Cite each material factual or legal claim inline using [source_id]. "
    "If the retrieved passages do not contain enough information to answer the question, "
    "explicitly reply: 'Insufficient evidence in retrieved passages.'"
)


def format_passages(passages: list[dict]) -> str:
    blocks = []
    for p in passages:
        blocks.append(f"[{p['source_id']}] ({p['act_name']}, {p['section_number']})\n{p['text']}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(question: str, passages: list[dict]) -> str:
    """Generate a cited answer from retrieved passages."""
    context_text = format_passages(passages)
    prompt = f"REFERENCE PASSAGES:\n{context_text}\n\nQUESTION:\n{question}\n\nANSWER:"
    return call_llm(prompt=prompt, system=GENERATOR_SYSTEM, temperature=0.0)
