"""Split all examples into train / val / test (about 80 / 10 / 10).

The one rule: similar questions stay in the SAME pile. If "eGFR at least 30"
is in training and "eGFR at least 45" is on the test, the test is too easy.
So we first group rules that share their key words, then deal out whole groups.

The 30 hand-written gold examples always go to the test set.

Usage: python3 scripts/split.py
"""
import glob
import random
import re
from collections import Counter

from common import load_jsonl, save_jsonl

SEED = 42          # fixed, so the split is the same every time you run it
TEST_SHARE = 0.10
VAL_SHARE = 0.10

# Words that say nothing about the TOPIC of a rule.
FILLER = set("""
a an the of to in on for with or and at by from is are be been has have had
not no any all its it this that than as per was were who which does do
patient patients patient's currently current currently active actively
history diagnosed diagnosis taking takes take uses use using on
least most below above under over more fewer less lower higher greater
or equal within past last years year months month weeks week days day
level levels count serum blood value test result positive negative
""".split())

# Different words for the same topic, so they land in the same group.
SAME_TOPIC = {
    "smoke": "smoking", "smokes": "smoking", "smoker": "smoking",
    "tobacco": "smoking", "pack": "smoking", "cigarettes": "smoking",
    "pregnant": "pregnancy", "hba1c": "a1c", "glomerular": "egfr",
    "hypertension": "blood-pressure", "pressure": "blood-pressure",
}


def topic_words(rule):
    words = re.findall(r"[a-z0-9]+", rule.lower())
    words = [SAME_TOPIC.get(w, w) for w in words]
    # drop filler words and plain numbers (thresholds like 30, 1.5, 120)
    return {w for w in words if w not in FILLER and not w.isdigit() and len(w) > 1}


def similar(a, b):
    if not a or not b:
        return False
    shared = len(a & b)
    return shared / len(a | b) >= 0.5 or a <= b or b <= a


def group_rules(rules):
    """Union-find: any two similar rules end up in the same group."""
    parent = {r: r for r in rules}

    def root(r):
        while parent[r] != r:
            r = parent[r]
        return r

    words = {r: topic_words(r) for r in rules}
    for i, a in enumerate(rules):
        for b in rules[i + 1:]:
            if similar(words[a], words[b]):
                parent[root(a)] = root(b)
    groups = {}
    for r in rules:
        groups.setdefault(root(r), []).append(r)
    return list(groups.values())


def main():
    gold = load_jsonl("data/gold/gold.jsonl")
    raw = [rec for f in sorted(glob.glob("data/raw/*.jsonl")) for rec in load_jsonl(f)]
    everything = gold + raw

    rules = sorted({rec["rule"] for rec in everything})
    groups = group_rules(rules)
    group_of = {r: i for i, g in enumerate(groups) for r in g}

    by_group = {}
    for rec in everything:
        by_group.setdefault(group_of[rec["rule"]], []).append(rec)

    # Groups that contain a gold rule go straight to test.
    gold_groups = {group_of[rec["rule"]] for rec in gold}
    others = [g for g in by_group if g not in gold_groups]
    random.Random(SEED).shuffle(others)

    n = len(everything)
    test = [rec for g in gold_groups for rec in by_group[g]]
    val, train = [], []
    for g in others:
        if len(test) < n * TEST_SHARE:
            test += by_group[g]
        elif len(val) < n * VAL_SHARE:
            val += by_group[g]
        else:
            train += by_group[g]

    for name, rows in [("train", train), ("val", val), ("test", test)]:
        random.Random(SEED).shuffle(rows)
        save_jsonl(f"data/{name}.jsonl", rows)
        yes = sum(r["answer"] == "yes" for r in rows)
        print(f"{name:5} {len(rows):4} examples   yes {yes} / no {len(rows) - yes}")

    # Show the biggest groups so a human can eyeball the grouping.
    print(f"\n{len(groups)} topic groups. Largest:")
    for g in sorted(groups, key=len, reverse=True)[:6]:
        print(f"  {len(g):2} rules, e.g. {g[:3]}")

    # Safety check: no rule appears in two piles.
    seen = Counter()
    for rows in (train, val, test):
        for r in {rec["rule"] for rec in rows}:
            seen[r] += 1
    assert max(seen.values()) == 1, "a rule leaked into two piles!"
    print("\nCheck passed: no rule appears in more than one pile.")


if __name__ == "__main__":
    main()
