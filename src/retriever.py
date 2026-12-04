"""Lightweight BM25 retriever over data/processed/corpus.jsonl.
Works completely offline with zero external vector-DB dependencies.
"""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

CORPUS_PATH = Path("data/processed/corpus.jsonl")
TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "by", "with",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "it",
    "as", "at", "from", "which", "shall", "may", "any", "such", "under", "not",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25Retriever:
    """Okapi BM25 retriever with Act/Section metadata filtering."""

    def __init__(self, corpus_path: Path = CORPUS_PATH, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[dict] = []
        self.doc_freqs: list[Counter] = []
        self.doc_lens: list[int] = []
        self.idf: dict[str, float] = {}
        self.inverted: dict[str, list[int]] = defaultdict(list)

        with corpus_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                rec = json.loads(line)
                tokens = tokenize(rec["text"])
                tf = Counter(tokens)
                self.docs.append(rec)
                self.doc_freqs.append(tf)
                self.doc_lens.append(len(tokens))
                for term in tf:
                    self.inverted[term].append(idx)

        n_docs = len(self.docs)
        self.avg_len = sum(self.doc_lens) / n_docs if n_docs else 1.0
        for term, posting in self.inverted.items():
            df = len(posting)
            self.idf[term] = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 5, split: str | None = None) -> list[dict]:
        """Return top_k passages with BM25 scores and stable source_ids."""
        q_tokens = tokenize(query)
        scores: dict[int, float] = defaultdict(float)

        for term in q_tokens:
            if term not in self.inverted:
                continue
            idf = self.idf[term]
            for doc_idx in self.inverted[term]:
                if split and self.docs[doc_idx].get("split") != split:
                    continue
                tf = self.doc_freqs[doc_idx][term]
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
                scores[doc_idx] += idf * (tf * (self.k1 + 1)) / denom

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results: list[dict] = []
        for doc_idx, score in ranked:
            item = dict(self.docs[doc_idx])
            item["score"] = round(score, 4)
            results.append(item)
        return results


if __name__ == "__main__":
    retriever = BM25Retriever()
    sample_q = "What is the time limit for filing an appeal under Right to Information Act?"
    hits = retriever.search(sample_q, top_k=3)
    print(f"Query: {sample_q}\n")
    for h in hits:
        print(f"[{h['source_id']}] (score={h['score']}) {h['act_name']} | {h['section_number']}")
        print(h["text"][:220].replace("\n", " "), "...\n")
