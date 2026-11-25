"""Add a new batch of examples to a raw data file, safely.

Usage:
  python3 scripts/add_batch.py <batch_file> <target_file>
  pbpaste | python3 scripts/add_batch.py - data/raw/openai.jsonl

For each line in the batch it:
  - skips blank lines and junk that isn't JSON (e.g. stray chat text)
  - skips examples that fail validation (bad answer, made-up evidence)
  - skips exact duplicates of anything already in data/ (same rule + note)
and appends only the good, new ones to the target file.
"""
import glob
import json
import sys

from validate import problems

ROOT = __file__.rsplit("/scripts/", 1)[0]


def key(rec):
    return (rec["rule"].strip().lower(), rec["note"].strip().lower())


def existing_keys():
    keys = set()
    for path in glob.glob(f"{ROOT}/data/**/*.jsonl", recursive=True):
        for line in open(path):
            if line.strip():
                keys.add(key(json.loads(line)))
    return keys


def main(batch_path, target_path):
    src = sys.stdin if batch_path == "-" else open(batch_path)
    seen = existing_keys()
    added, junk, invalid, dupes = [], 0, 0, 0
    for line in src:
        # strip whitespace, stray trailing backslashes/commas from copy-paste
        line = line.strip().rstrip("\\,").strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            junk += 1
            continue
        if problems(rec):
            invalid += 1
            continue
        if key(rec) in seen:
            dupes += 1
            continue
        seen.add(key(rec))
        added.append(rec)
    with open(target_path, "a") as f:
        for rec in added:
            f.write(json.dumps(rec) + "\n")
    yes = sum(r["answer"] == "yes" for r in added)
    print(f"added {len(added)} (yes {yes} / no {len(added) - yes}) | "
          f"skipped: {dupes} duplicates, {invalid} invalid, {junk} non-JSON lines")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
