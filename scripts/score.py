"""Grade a file of exam replies (made by run_exam.py) on three scores.

1. Valid JSON   - reply is ONLY the JSON object with "answer" and "evidence" (nothing extra)
2. Right answer - the yes/no matches the correct one
3. Real evidence - the quoted sentence really appears in the note (not made up)
   + Exact evidence - it quoted the SAME sentence as the answer key (stricter: pasting
     the whole note counts as "real" but not as "exact")

For scores 2 and 3 we still read the answer if the JSON was wrapped in extra text
or ```code fences```, so a formatting slip doesn't hide whether it got it right.

Usage: python3 scripts/score.py outputs/qwen/baseline_replies.jsonl outputs/qwen/baseline.json
"""
import json
import re
import sys

from common import load_jsonl


def parse_strict(reply):
    try:
        obj = json.loads(reply.strip())
    except json.JSONDecodeError:
        return None
    ok = (isinstance(obj, dict) and set(obj) == {"answer", "evidence"}
          and obj["answer"] in ("yes", "no") and isinstance(obj["evidence"], str))
    return obj if ok else None


def parse_lenient(reply):
    """Find the first {...} in the reply and try to read it."""
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def pct(n, total):
    return round(100 * n / total, 1) if total else 0.0


def main():
    replies_path, out_path = sys.argv[1], sys.argv[2]
    rows = load_jsonl(replies_path)
    valid = right = real = exact = 0
    mistakes = []
    for r in rows:
        if parse_strict(r["reply"]):
            valid += 1
        obj = parse_lenient(r["reply"]) or {}
        answer = str(obj.get("answer", "")).strip().lower()
        evidence = str(obj.get("evidence", "")).strip()
        is_right = answer == r["answer"]
        is_real = bool(evidence) and evidence in r["note"]
        right += is_right
        real += is_real
        exact += evidence.rstrip(". ") == r["evidence"].strip().rstrip(". ")
        if not is_right:
            mistakes.append({"rule": r["rule"], "correct": r["answer"], "reply": r["reply"]})

    n = len(rows)
    summary = {
        "model": rows[0]["model"] if rows else None,
        "questions": n,
        "valid_json_pct": pct(valid, n),
        "right_answer_pct": pct(right, n),
        "real_evidence_pct": pct(real, n),
        "exact_evidence_pct": pct(exact, n),
        "mistakes": mistakes,
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Model: {summary['model']}   Questions: {n}")
    print(f"  Valid JSON:     {summary['valid_json_pct']}%")
    print(f"  Right answer:   {summary['right_answer_pct']}%")
    print(f"  Real evidence:  {summary['real_evidence_pct']}%")
    print(f"  Exact evidence: {summary['exact_evidence_pct']}%")
    print(f"Saved to {out_path} ({len(mistakes)} wrong answers listed inside)")


if __name__ == "__main__":
    main()
