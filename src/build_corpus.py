"""Build the structure-aware legal corpus (data/processed/corpus.jsonl)
from kanoonhq/open-laws parquet files + central_acts_catalog.csv.
"""

import json
import re
from pathlib import Path
import pandas as pd

ACTS_PARQUET = Path("data/raw/open_laws/indian_central_acts.parquet")
SECTIONS_PARQUET = Path("data/raw/open_laws/indian_central_act_sections.parquet")
CATALOG_CSV = Path("data/processed/central_acts_catalog.csv")
OUT_CORPUS = Path("data/processed/corpus.jsonl")

MAX_CHUNK_CHARS = 2200

# Held-out Acts reserved exclusively for unbiased evaluation in Phase 5
HELD_OUT_KEYWORDS = (
    "limitation act",
    "domestic violence",
    "specific relief",
)


def normalize_title(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"^the\s+", "", s)
    s = re.sub(r",?\s*\d{4}$", "", s)
    s = re.sub(r"\bact\b", "", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_long_section(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split an oversized section at subsection/proviso boundaries while keeping context."""
    if len(text) <= max_chars:
        return [text]

    # Prefer splitting before subsection markers like (1), (2) or Provisos/Explanations
    parts = re.split(r"(?=\n\(\d+[A-Za-z]?\)\s|\nProvided that\b|\nExplanation\b)", text)
    chunks: list[str] = []
    buf = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if buf and len(buf) + len(part) + 1 > max_chars:
            chunks.append(buf)
            buf = part
        else:
            buf = f"{buf}\n{part}".strip() if buf else part
    if buf:
        chunks.append(buf)

    # Fallback hard-split on sentences if a single subsection still exceeds max_chars
    final_chunks: list[str] = []
    for c in chunks:
        if len(c) <= max_chars:
            final_chunks.append(c)
        else:
            for i in range(0, len(c), max_chars):
                final_chunks.append(c[i : i + max_chars].strip())
    return final_chunks


def main() -> None:
    OUT_CORPUS.parent.mkdir(parents=True, exist_ok=True)
    acts_df = pd.read_parquet(ACTS_PARQUET)
    sec_df = pd.read_parquet(SECTIONS_PARQUET)
    cat_df = pd.read_csv(CATALOG_CSV)

    # Map normalized title -> catalog status & kaggle_url
    cat_map: dict[str, dict] = {}
    for _, row in cat_df.iterrows():
        key = normalize_title(row["act_name"])
        if key not in cat_map:
            cat_map[key] = {
                "catalog_status": row["status"],
                "kaggle_url": "" if pd.isna(row.get("kaggle_url")) else str(row["kaggle_url"]),
            }

    # Filter out repealed Acts
    active_acts = acts_df[~acts_df["is_repealed"]].copy()
    act_meta = active_acts.set_index("act_id").to_dict(orient="index")

    written = 0
    held_out_count = 0
    seen_acts = set()

    with OUT_CORPUS.open("w", encoding="utf-8") as out:
        for _, sec in sec_df.iterrows():
            act_id = sec["act_id"]
            if act_id not in act_meta:
                continue
            meta = act_meta[act_id]
            act_title = str(meta["title"]).strip()
            seen_acts.add(act_id)

            raw_text = clean_text(str(sec.get("full_text") or ""))
            if not raw_text:
                continue

            sec_num = str(sec.get("section_number") or "").strip()
            heading = str(sec.get("heading") or "").strip()
            chapter = str(sec.get("chapter_name") or "").strip()
            norm_act = normalize_title(act_title)
            cat_info = cat_map.get(norm_act, {"catalog_status": "active", "kaggle_url": ""})

            is_held_out = any(kw in act_title.lower() for kw in HELD_OUT_KEYWORDS)
            split_name = "held_out" if is_held_out else "train_pilot"

            sub_chunks = split_long_section(raw_text)
            for idx, chunk_body in enumerate(sub_chunks, start=1):
                source_id = sec["id"] if len(sub_chunks) == 1 else f"{sec['id']}#p{idx}"
                header_prefix = f"{act_title} | {sec_num}"
                if heading:
                    header_prefix += f" — {heading}"

                record = {
                    "source_id": source_id,
                    "act_id": act_id,
                    "act_name": act_title,
                    "act_number": str(meta.get("act_number") or ""),
                    "enactment_date": str(meta.get("enactment_date") or ""),
                    "category": str(meta.get("category") or ""),
                    "chapter_name": chapter,
                    "section_number": sec_num,
                    "section_title": heading,
                    "part": idx,
                    "total_parts": len(sub_chunks),
                    "text": f"{header_prefix}\n{chunk_body}",
                    "status": cat_info["catalog_status"],
                    "split": split_name,
                    "source_url": cat_info["kaggle_url"],
                    "source_dataset": "kanoonhq/open-laws",
                    "corpus_cutoff": "2026-09",
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
                if is_held_out:
                    held_out_count += 1

    print(f"Active Acts included: {len(seen_acts)}")
    print(f"Total chunks written to {OUT_CORPUS}: {written}")
    print(f"  train_pilot chunks: {written - held_out_count}")
    print(f"  held_out chunks:    {held_out_count}")


if __name__ == "__main__":
    main()
