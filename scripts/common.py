"""Shared pieces: the exact prompt the model sees, and the chat format.

Every script imports from here so training, baseline and evaluation
all ask the model the exact same question.
"""
import json

# The fixed instruction. It never changes between examples; only the
# rule and the note change.
SYSTEM_PROMPT = (
    "You screen patients for clinical trials. You get one eligibility rule "
    "and a patient note. Decide if the patient meets the rule. Reply with "
    'strict JSON only: {"answer": "yes" or "no", "evidence": "<the exact '
    'sentence from the note that supports your answer>"}'
)


def format_user(rule, note):
    """The 'question' half of an example."""
    return f"Rule: {rule}\n\nNote:\n{note}"


def format_answer(answer, evidence):
    """The 'correct answer' half of an example, as a JSON string."""
    return json.dumps({"answer": answer, "evidence": evidence})


def to_chat(record):
    """Turn a flat record {rule, note, answer, evidence} into the chat
    format the training libraries expect."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user(record["rule"], record["note"])},
            {"role": "assistant", "content": format_answer(record["answer"], record["evidence"])},
        ]
    }


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
