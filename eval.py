import argparse
import csv
import json
import re
import string
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple, Union

# Articles to strip during normalization (per SQuAD-style evaluation)
ARTICLES = {"a", "an", "the"}
# Translation table to strip punctuation efficiently
PUNCT_TABLE = str.maketrans("", "", string.punctuation)

def normalize_answer(s: str) -> str:
    """
    Normalize text for robust string matching:
      1) lowercase
      2) remove punctuation
      3) remove English articles (a/an/the)
      4) collapse multiple spaces
    """
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = s.translate(PUNCT_TABLE)               # remove punctuation
    s = re.sub(r"\b(a|an|the)\b", " ", s)      # remove articles
    s = " ".join(s.split())                    # standardize whitespace
    return s

def exact_match(pred: str, gold: Union[str, List[str]]) -> int:
    """
    Exact Match after normalization.
    Returns 1 if the normalized prediction matches ANY normalized gold string; else 0.
    """
    if pred is None or pred == "":
        return 0
    pred_n = normalize_answer(pred)
    gset: Set[str] = set([gold]) if isinstance(gold, str) else set(gold)
    return int(any(pred_n == normalize_answer(g) for g in gset))

def f1_score(pred: str, gold: Union[str, List[str]]) -> Tuple[float, float, float]:
    """
    Token-level F1 with precision and recall. If multiple gold strings exist,
    we compute scores against each gold and take the maximum F1 (standard practice).

    Special case: if either side is one of {'yes','no','noanswer'},
    we only award score when the normalized strings match exactly.
    This avoids spurious partial overlaps (e.g., 'yes' overlapping tokens in a sentence).
    """
    if pred is None or pred == "":
        return 0.0, 0.0, 0.0

    pred_n = normalize_answer(pred)
    gset: List[str] = [gold] if isinstance(gold, str) else list(gold)
    special = {"yes", "no", "noanswer"}

    best = (0.0, 0.0, 0.0)  # (f1, precision, recall)
    for g in gset:
        gold_n = normalize_answer(g)

        # strict handling for yes/no/noanswer-style labels
        if (pred_n in special) or (gold_n in special):
            if pred_n == gold_n:
                return 1.0, 1.0, 1.0
            else:
                continue

        # standard token-level overlap
        ptoks = pred_n.split()
        gtoks = gold_n.split()
        if not ptoks or not gtoks:
            continue
        common = Counter(ptoks) & Counter(gtoks)
        num_same = sum(common.values())
        if num_same == 0:
            continue

        precision = num_same / len(ptoks)
        recall = num_same / len(gtoks)
        f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)

        if f1 > best[0]:
            best = (f1, precision, recall)
    return best



def load_jsonl_or_json(path: Union[str, Path]) -> List[dict]:
    """
    Load a .jsonl (one JSON object per line) or .json (list of objects) file
    and return a list of records (dict).
    """
    path = Path(path)
    data: List[dict] = []
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data.append(json.loads(line))
    elif path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
            if isinstance(obj, list):
                data = obj
            else:
                raise ValueError("JSON must be a list where each item is a QA example.")
    else:
        raise ValueError("Only .jsonl or .json files are supported.")
    return data

def load_alias_file(alias_path: Union[str, Path]) -> Dict[str, Set[str]]:
    """
    Load an alias TSV mapping qid -> set of acceptable aliases.

    File format (tab-separated):
        qid<TAB>alias1||alias2||alias3

    Example:
        qrecc_001\tPA||physician assistant||physician assistants
    """
    aliases: Dict[str, Set[str]] = defaultdict(set)
    with Path(alias_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            qid, alias_str = line.split("\t", 1)
            for a in alias_str.split("||"):
                a = a.strip()
                if a:
                    aliases[qid].add(a)
    return aliases

def evaluate(
    records: List[dict],
    answer_col: str = "Final Answer",
    gold_col: str = "ground_truth",
    qid_col: str = "qid",
    alias_map: Dict[str, Set[str]] = None,
):
    """
    Evaluate a list of QA records.

    Args:
      records: list of dicts, each containing at least qid, answer_col, gold_col.
      answer_col: which prediction field to read (default: "Final Answer").
      gold_col: which reference field to read (default: "ground_truth").
      qid_col: key name for the example ID (default: "qid").
      alias_map: optional dict mapping qid -> set of aliases to accept as gold.

    Returns:
      summary: dict with dataset-level EM / F1 / ROUGE / BLEU scores
      per_item: list of per-example dicts with scores and predictions/gold
    """
    alias_map = alias_map or {}
    per_item = []
    em_sum = f1_sum = p_sum = r_sum = 0.0

    for row in records:
        qid = row.get(qid_col)
        pred = row.get(answer_col, "")
        gold = row.get(gold_col, "")

        # Construct the set/list of acceptable gold answers (with aliases if provided).
        gold_candidates: Union[str, List[str]]
        if qid in alias_map and alias_map[qid]:
            gold_candidates = [gold] + list(alias_map[qid])
        else:
            gold_candidates = gold

        em = exact_match(pred, gold_candidates)
        f1, p, r = f1_score(pred, gold_candidates)

        em_sum += em
        f1_sum += f1
        p_sum += p
        r_sum += r

        per_item.append({
            "qid": qid,
            "prediction": pred,
            "gold": gold if isinstance(gold, str) else " | ".join(gold),
            "EM": em,
            "F1": f1,
            "Precision": p,
            "Recall": r,
        })

    n = max(1, len(records))
    summary = {
        "N": len(records),
        "EM": em_sum / n,
        "F1": f1_sum / n,
        "Precision": p_sum / n,
        "Recall": r_sum / n,
    }
    return summary, per_item

def main():
    """Command-line interface for the evaluator."""
    ap = argparse.ArgumentParser(description="Evaluate QA predictions (EM/F1/ROUGE/BLEU).")
    ap.add_argument("--input", required=True, help="Path to results.jsonl or results.json")
    ap.add_argument("--answer-col", default="Final Answer",
                    help="Prediction field to evaluate (default: 'Final Answer').")
    ap.add_argument("--gold-col", default="ground_truth",
                    help="Reference field (default: 'ground_truth').")
    ap.add_argument("--qid-col", default="qid",
                    help="Question/example ID field (default: 'qid').")
    ap.add_argument("--alias-file", default=None,
                    help="Optional TSV: qid<TAB>alias1||alias2.. to extend acceptable gold answers.")
    ap.add_argument("--per-item-csv", default="per_item_scores.csv",
                    help="Output path for per-item breakdown CSV.")
    args = ap.parse_args()

    records = load_jsonl_or_json(args.input)
    alias_map = load_alias_file(args.alias_file) if args.alias_file else None
    summary, per_item = evaluate(records,
                                 answer_col=args.answer_col,
                                 gold_col=args.gold_col,
                                 qid_col=args.qid_col,
                                 alias_map=alias_map)

    print(f"\n{'='*60}")
    print(f"Evaluation Results (N={summary['N']})")
    print(f"{'='*60}")
    print(f"Exact Match (EM):     {summary['EM']:.4f}")
    print(f"Token F1:            {summary['F1']:.4f}")
    print(f"Token Precision:     {summary['Precision']:.4f}")
    print(f"Token Recall:        {summary['Recall']:.4f}")
    print(f"{'='*60}\n")

    # Save per-example details for error analysis.
    with open(args.per_item_csv, "w", newline="", encoding="utf-8") as w:
        fieldnames = [
            "qid", "prediction", "gold", "EM", "F1", "Precision", "Recall"
        ]
        writer = csv.DictWriter(w, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_item)
    print(f"Per-item breakdown saved to {args.per_item_csv}")

if __name__ == "__main__":
    main()
