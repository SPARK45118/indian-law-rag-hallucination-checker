"""Parse the official Alphabetical List of Central Acts PDF and cross-reference
it with the Kaggle Indian laws CSV.
"""

import csv
import json
import re
from pathlib import Path
from pypdf import PdfReader

PDF_PATH = Path("data/raw/alphabetical_list_of_central_acts.pdf")
KAGGLE_CSV = Path("data/raw/indian_laws_and_acts_v2.csv")
OUT_CSV = Path("data/processed/central_acts_catalog.csv")
OUT_JSONL = Path("data/processed/central_acts_catalog.jsonl")


def normalize_title(title: str) -> str:
    """Normalize an Act title for fuzzy-exact matching."""
    t = title.lower().strip()
    t = re.sub(r"^the\s+", "", t)
    t = re.sub(r"\bact,?\s*\d{4}$", "act", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def parse_pdf(pdf_path: Path) -> list[dict]:
    """Extract numbered Act entries from the 19-page Central Acts PDF."""
    reader = PdfReader(str(pdf_path))
    lines: list[str] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        first_nonempty = True
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            # Skip only the page number at the top/bottom of each page
            if first_nonempty and line == str(page_idx):
                first_nonempty = False
                continue
            first_nonempty = False
            if line in ("ALPHABETICAL LIST OF CENTRAL ACTS", "S.No Name of the Act Year Act", "No.", "* Spent Act.", "* Spent Act", " spent Act.", "*"):
                continue
            if (
                line.startswith("Spent Act")
                or line.startswith("1. (Struck down")
                or line.startswith("1. 61(1985)")
                or line.startswith("1. Struck down")
                or line.startswith("suspend the sentence")
                or line.startswith("Union of India on")
                or "Supreme Court of India in Supreme Court Advocates" in line
            ):
                continue
            line = re.sub(r"\s*Union of India on 16th\s*October,\s*2015\.?", "", line).strip()
            if not line:
                continue
            lines.append(line)

    # Join lines into records starting with optional letter + "<S.No>."
    records: list[str] = []
    current = ""
    entry_start = re.compile(r"^(?:[A-Z]\s+)?(\d{1,3})\.\s*(.*)$")
    for line in lines:
        m = entry_start.match(line)
        if m:
            if current:
                records.append(current)
            current = f"{m.group(1)}. {m.group(2)}".strip()
        else:
            # Handle standalone letter prefix or continuation
            if re.fullmatch(r"[A-Z]", line):
                continue
            if current:
                current = f"{current} {line}".strip()
    if current:
        records.append(current)

    parsed: list[dict] = []
    # Pattern: "<s_no>. <act_name> <year> <act_no><marker?>"
    row_re = re.compile(r"^(\d{1,3})\.\s+(.+?)\s+(\d{4})\s+(\d+[\*1]?)$")
    for rec in records:
        rec_clean = re.sub(r"\s+", " ", rec).strip()
        m = row_re.match(rec_clean)
        if not m:
            print(f"[WARN] Could not parse record: {rec_clean}")
            continue
        s_no = int(m.group(1))
        act_name = m.group(2).strip()
        year = int(m.group(3))
        raw_act_no = m.group(4).strip()

        status = "active"
        act_no = raw_act_no
        if raw_act_no.endswith("*") or raw_act_no.endswith("\uf02a"):
            status = "spent"
            act_no = raw_act_no[:-1]
        elif s_no in (360, 576) and raw_act_no.endswith("1"):
            status = "struck_down"
            act_no = raw_act_no[:-1]

        parsed.append({
            "s_no": s_no,
            "act_name": act_name,
            "year": year,
            "act_no": act_no,
            "status": status,
            "corpus_cutoff": "2026-09",
        })
    return parsed


def load_kaggle_index(csv_path: Path) -> dict[str, list[dict]]:
    """Index Kaggle CSV rows by normalized title for matching."""
    index: dict[str, list[dict]] = {}
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            norm = normalize_title(row["title"])
            index.setdefault(norm, []).append(row)
    return index


def match_kaggle(act: dict, kaggle_index: dict[str, list[dict]]) -> tuple[str, str]:
    """Find best matching Kaggle URL and title for an Act."""
    norm = normalize_title(act["act_name"])
    candidates = kaggle_index.get(norm, [])
    if not candidates:
        return "", ""
    # Prefer Union of India and matching year
    year_str = str(act["year"])
    for c in candidates:
        if "union" in c["source"].lower() and year_str in c["published_date"]:
            return c["url"], c["title"]
    for c in candidates:
        if "union" in c["source"].lower():
            return c["url"], c["title"]
    return candidates[0]["url"], candidates[0]["title"]


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    acts = parse_pdf(PDF_PATH)
    kaggle_index = load_kaggle_index(KAGGLE_CSV)

    matched = 0
    for act in acts:
        url, k_title = match_kaggle(act, kaggle_index)
        act["kaggle_url"] = url
        act["kaggle_title"] = k_title
        if url:
            matched += 1

    fieldnames = ["s_no", "act_name", "year", "act_no", "status", "corpus_cutoff", "kaggle_url", "kaggle_title"]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(acts)

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for act in acts:
            f.write(json.dumps(act, ensure_ascii=False) + "\n")

    spent = sum(1 for a in acts if a["status"] == "spent")
    struck = sum(1 for a in acts if a["status"] == "struck_down")
    active = sum(1 for a in acts if a["status"] == "active")
    print(f"Total parsed from PDF: {len(acts)}")
    print(f"  Active: {active} | Spent (*): {spent} | Struck down: {struck}")
    print(f"  Matched in Kaggle CSV: {matched} / {len(acts)}")
    print(f"Saved to {OUT_CSV} and {OUT_JSONL}")


if __name__ == "__main__":
    main()
