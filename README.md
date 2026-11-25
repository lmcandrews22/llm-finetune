# LLM Fine-Tuning Learning Project

Fine-tune a small open-source LLM (Qwen2.5-7B-Instruct) with QLoRA on one
narrow task, and prove it beats the base model on a held-out test set.

## Task: clinical trial screening (fake data only)

The model reads a short **fake** patient note plus **one** eligibility rule
for a clinical trial, and decides if the patient meets it.

- **Input:** a rule (e.g. "Does not currently smoke") + a patient note
- **Output:** strict JSON
  `{"answer": "yes" | "no", "evidence": "<exact sentence copied from the note>"}`

Example: note "62-year-old male. Diagnosed with Type 2 diabetes in 2022.
Non-smoker." + rule "Does not currently smoke" -> `{"answer": "yes", "evidence": "Non-smoker."}`

**Scored on:** valid-JSON rate, yes/no accuracy, and evidence-is-real rate
(the quoted sentence actually appears in the note).

No real patient data is used anywhere in this project.

## Layout
- `data/gold/`  hand-written gold examples (~30)
- `data/raw/`   unlabeled raw text to be labeled
- `data/`       final train/val/test JSONL (80/10/10)
- `scripts/`    small, single-purpose scripts
- `outputs/`    baseline.json, eval results, adapters, GGUF

## Plan
1. Scaffold repo ✅
2. Build 1,000–2,000 examples (30 gold + Claude API labeling, validated)
3. Split 80/10/10 — test set is never trained on
4. Baseline: untuned model on test set → `outputs/baseline.json`
5. QLoRA train (dry run on Qwen2.5-0.5B first) on a single 24GB GPU
6. Evaluate tuned model, before/after table
7. Export GGUF, run locally with Ollama
8. Write up results, cost, how to reproduce

## Results
_TBD_
