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
- `data/raw/`   labeled examples by source (ChatGPT batches, Claude chat batches)
- `data/train.jsonl`, `val.jsonl`, `test.jsonl`  the split (568 / 80 / 144)
- `scripts/`    small, single-purpose scripts:
  - `add_batch.py`  validate + dedupe a pasted batch and append it
  - `validate.py`   check a file (fields, evidence really in the note, yes/no balance)
  - `split.py`      group similar rules, then deal whole groups into train/val/test
  - `common.py`     shared prompt and helpers
- `outputs/`    baseline.json, eval results, adapters, GGUF

## Plan
1. Scaffold repo ✅
2. Build examples ✅ 792 total (30 hand-written gold + ChatGPT + Claude chat), every answer hand-reviewed, ~50/50 yes/no
3. Split ✅ 568 train / 80 val / 144 test. Similar rules stay in one pile; gold goes to test; test is never trained on
4. Baseline ✅ untuned Qwen2.5-7B-Instruct (Ollama, 4-bit, temp 0) on the 144-question test → `outputs/baseline.json`
5. Dry run ✅ Qwen2.5-0.5B on free Colab T4 (`notebooks/dry_run.ipynb`), 60 steps, ~1.5 min.
   Loss 0.11 → 0.05 (val 0.086 → 0.055), 2/3 val answers fully right, adapter 34 MB
6. QLoRA train Qwen2.5-7B for real
7. Evaluate tuned model, before/after table
8. Export GGUF, run locally with Ollama
9. Write up results, cost, how to reproduce

## Later (roadmap)
- **Qwen vs. Llama:** after Qwen is done end to end, train Llama 3.1 8B (Meta) on the
  same train split and score it on the same test set. Compare before/after for both.

## Results
| Model | Valid JSON | Right answer | Real evidence | Exact evidence |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct, untuned (baseline) | 100.0% | 81.2% | 97.2% | 65.3% |
| Qwen2.5-7B-Instruct, fine-tuned | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

Baseline mistakes (27/144) are mostly numbers and boundaries: "inclusive" ranges,
age exactly 65, BP exactly 90, BMI/MAP/pack-year math, and 22 of the 27 are saying
"no" when the answer is "yes".

Reproduce: `python3 scripts/run_exam.py qwen2.5:7b-instruct outputs/baseline_replies.jsonl`
then `python3 scripts/score.py outputs/baseline_replies.jsonl outputs/baseline.json`
