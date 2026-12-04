"""Phase 5 multi-metric evaluator for RAGTruth-style Indian-law datasets.

Compares predicted `claims` against adjudicated `gold_claims` (when present)
and reports claim-level Precision/Recall/F1 per label, false-alarm rate,
abstention quality, and citation presence, split by `train_pilot` vs `held_out`.
"""

import json
from collections import Counter
from pathlib import Path

EVAL_PATH = Path("data/eval/ragtruth_indian_law.jsonl")
LABELS = ("SUPPORTED", "CONTRADICTED", "NOT_SUPPORTED")


def normalize_claim(text: str) -> str:
    return " ".join(text.lower().strip().split())


def compute_metrics(records: list[dict]) -> dict:
    total = len(records)
    if not total:
        return {"count": 0}

    label_counts = Counter()
    tp, fp, fn = Counter(), Counter(), Counter()
    gold_total = 0
    false_alarms = 0
    supported_gold = 0
    abstain_correct = 0
    abstain_total = 0
    cited_claims = 0
    total_pred_claims = 0

    for rec in records:
        pred_claims = rec.get("claims", [])
        gold_claims = rec.get("gold_claims", [])

        for c in pred_claims:
            lbl = c.get("label", "NOT_SUPPORTED")
            label_counts[lbl] += 1
            total_pred_claims += 1
            if c.get("source_id"):
                cited_claims += 1

        if rec.get("expected_abstain"):
            abstain_total += 1
            if "insufficient evidence" in rec.get("generated_answer", "").lower() or rec.get("overall_status") == "ABSTAINED":
                abstain_correct += 1

        if gold_claims:
            pred_map = {normalize_claim(c.get("claim_text", "")): c.get("label") for c in pred_claims}
            for gc in gold_claims:
                gold_total += 1
                g_lbl = gc.get("label")
                p_lbl = pred_map.get(normalize_claim(gc.get("claim_text", "")))
                if g_lbl == "SUPPORTED":
                    supported_gold += 1
                    if p_lbl in ("CONTRADICTED", "NOT_SUPPORTED"):
                        false_alarms += 1
                if p_lbl == g_lbl:
                    tp[g_lbl] += 1
                else:
                    if p_lbl in LABELS:
                        fp[p_lbl] += 1
                    if g_lbl in LABELS:
                        fn[g_lbl] += 1

    per_label = {}
    for lbl in LABELS:
        p = tp[lbl] / (tp[lbl] + fp[lbl]) if (tp[lbl] + fp[lbl]) else 0.0
        r = tp[lbl] / (tp[lbl] + fn[lbl]) if (tp[lbl] + fn[lbl]) else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        per_label[lbl] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    return {
        "examples": total,
        "predicted_claim_distribution": dict(label_counts),
        "citation_attachment_rate": round(cited_claims / total_pred_claims, 4) if total_pred_claims else 0.0,
        "adjudicated_gold_claims": gold_total,
        "false_alarm_rate": round(false_alarms / supported_gold, 4) if supported_gold else None,
        "abstention_accuracy": round(abstain_correct / abstain_total, 4) if abstain_total else None,
        "per_label_prf": per_label if gold_total else "No gold_claims adjudicated yet",
    }


def main() -> None:
    if not EVAL_PATH.exists():
        print(f"Missing {EVAL_PATH}")
        return
    records = [json.loads(line) for line in EVAL_PATH.open("r", encoding="utf-8") if line.strip()]
    for split in ("all", "train_pilot", "held_out"):
        subset = records if split == "all" else [r for r in records if r.get("split") == split]
        print(f"\n=== Split: {split} ===")
        print(json.dumps(compute_metrics(subset), indent=2))


if __name__ == "__main__":
    main()
