"""Give the exam (data/test.jsonl) to a model running in Ollama, and save its replies.

Every question gets the same instructions (SYSTEM_PROMPT) plus one rule and one note.
Temperature is 0, so the same question always gets the same answer (fair to compare).
We do NOT force JSON mode: following the format is part of what we are testing.

Usage:
  python3 scripts/run_exam.py qwen2.5:7b-instruct outputs/qwen/baseline_replies.jsonl
  python3 scripts/run_exam.py qwen2.5:7b-instruct outputs/qwen/test5.jsonl --limit 5
"""
import json
import sys
import time
import urllib.request

from common import SYSTEM_PROMPT, format_user, load_jsonl, save_jsonl

OLLAMA_URL = "http://localhost:11434/api/chat"


def ask(model, rule, note):
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user(rule, note)},
        ],
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 4096},
    }
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())["message"]["content"]


def main():
    model, out_path = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None

    questions = load_jsonl("data/test.jsonl")[:limit]
    results = []
    start = time.time()
    for i, q in enumerate(questions, 1):
        reply = ask(model, q["rule"], q["note"])
        results.append({**q, "model": model, "reply": reply})
        print(f"[{i}/{len(questions)}] {time.time() - start:5.0f}s  {q['rule'][:60]}")
    save_jsonl(out_path, results)
    print(f"\nSaved {len(results)} replies to {out_path}")


if __name__ == "__main__":
    main()
