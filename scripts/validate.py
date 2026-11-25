"""Check a file of flat examples: {rule, note, answer, evidence} per line.

Usage: python3 scripts/validate.py data/gold/gold.jsonl

Every example must:
  - have all four fields, as non-empty text
  - have answer exactly "yes" or "no"
  - have evidence that appears word-for-word in the note
It also reports the yes/no balance and how many different rules there are.
"""
import sys
from collections import Counter

from common import load_jsonl

FIELDS = ["rule", "note", "answer", "evidence"]


def problems(rec):
    errs = []
    for f in FIELDS:
        if not isinstance(rec.get(f), str) or not rec[f].strip():
            errs.append(f"missing or empty '{f}'")
    if errs:
        return errs
    if rec["answer"] not in ("yes", "no"):
        errs.append(f"answer must be 'yes' or 'no', got {rec['answer']!r}")
    if rec["evidence"] not in rec["note"]:
        errs.append("evidence is not copied exactly from the note")
    return errs


def main(path):
    rows = load_jsonl(path)
    bad = 0
    for i, rec in enumerate(rows, 1):
        for e in problems(rec):
            bad += 1
            print(f"line {i}: {e}")
    answers = Counter(r.get("answer") for r in rows)
    rules = Counter(r.get("rule") for r in rows)
    print(f"\n{len(rows)} examples, {bad} problems")
    print(f"yes: {answers['yes']}  no: {answers['no']}  distinct rules: {len(rules)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1])
