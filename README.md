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
- `notebooks/`  `dry_run.ipynb`, `qwen/train_7b.ipynb`, `llama/train_llama.ipynb`
- `outputs/qwen/`, `outputs/llama/`  each model's exam replies, scores, Modelfile, GGUF, spreadsheet
  (data and scripts are shared, so both models get the exact same questions and scoring)

## Plan
1. Scaffold repo ✅
2. Build examples ✅ 792 total (30 hand-written gold + ChatGPT + Claude chat), every answer hand-reviewed, ~50/50 yes/no
3. Split ✅ 568 train / 80 val / 144 test. Similar rules stay in one pile; gold goes to test; test is never trained on
4. Baseline ✅ untuned Qwen2.5-7B-Instruct (Ollama, 4-bit, temp 0) on the 144-question test → `outputs/qwen/baseline.json`
5. Dry run ✅ Qwen2.5-0.5B on free Colab T4 (`notebooks/dry_run.ipynb`), 60 steps, ~1.5 min.
   Loss 0.11 → 0.05 (val 0.086 → 0.055), 2/3 val answers fully right, adapter 34 MB
6. Real run ✅ Qwen2.5-7B QLoRA on 1x RTX A6000 (Lambda, $1.09/hr) via `notebooks/qwen/train_7b.ipynb`.
   2 epochs (222 packed steps) in ~2 min. Val loss best at step 100 (0.0055), flat after (mild overfit; 1 epoch likely enough).
   Practice quiz on val: 98.8% JSON / 97.5% right / 80% exact evidence
7. Evaluate ✅ same 144-question test, same Ollama settings (4-bit, temp 0)
8. Export GGUF ✅ `outputs/qwen/qwen7b_tuned.Q4_K_M.gguf` (not in git), Ollama name `qwen-tuned`
9. Write-up ✅ [Qwen write-up](https://claude.ai/artifact/SVJjUo6HaTRmVK9FrEHff3), [Llama write-up](https://claude.ai/artifact/PTmXAkqEdnUYvfxUq3ZDUV), [Qwen vs. Llama comparison](https://claude.ai/artifact/Sucm7BDPogqMir4H5y7XBd)

## Later (roadmap)
- **Qwen vs. Llama ✅ done 2026-11-28 (results above):** train Llama 3.1 8B (Meta) on the same train split
  with the same settings, score it on the same test set, compare before/after for both.
  1. Baseline ✅ 2026-11-28 → `outputs/llama/baseline.json` (82.6% right, but only 37.5% exact evidence:
     it usually quotes a fragment of the sentence instead of the whole thing). Command: `ollama pull llama3.1:8b` (~4.9 GB), then
     `python3 scripts/run_exam.py llama3.1:8b outputs/llama/baseline_replies.jsonl` and score.py
  2. Trained ✅ on Lambda with `notebooks/llama/train_llama.ipynb` (copy of the Qwen notebook: Llama model
     name + Llama's chat markers; outputs `llama8b_tuned` GGUF, ~4.9 GB)
  3. Final exam ✅ as `llama-tuned` (`ollama create llama-tuned -f outputs/llama/Modelfile`; Unsloth's temp 1.5 / min_p removed)

## Results
| Model | Valid JSON | Right answer | Real evidence | Exact evidence |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct, untuned (baseline) | 100.0% | 81.2% | 97.2% | 65.3% |
| Qwen2.5-7B-Instruct, fine-tuned (QLoRA) | 100.0% | **89.6%** | **100.0%** | **98.6%** |
| Llama 3.1 8B Instruct, untuned (baseline) | 100.0% | 82.6% | 97.2% | 37.5% |
| Llama 3.1 8B Instruct, fine-tuned (QLoRA) | 100.0% | **90.3%** | **100.0%** | **97.9%** |

**Qwen vs. Llama:** after the same training, they finish basically tied (Llama 130/144 right vs. Qwen 129/144).
Training helped both by about the same amount (+8 points right answers). Llama fixed 14 / broke 3 / still wrong 11;
its quoting jumped 37.5% → 97.9%. Both still miss the same kind of question: number boundaries ("inclusive" ages,
BP/BMI cutoffs, MAP, pack-years). 9 questions stump both tuned models. Llama val quiz: 100 / 98.8 / 93.8.
Llama run: Lambda 1x A6000, 120 packed steps (~9 examples each), 2 epochs in ~2 min; val loss lowest at step 80.

Baseline mistakes (27/144) are mostly numbers and boundaries: "inclusive" ranges,
age exactly 65, BP exactly 90, BMI/MAP/pack-year math, and 22 of the 27 are saying
"no" when the answer is "yes".

Fine-tuned vs. baseline, question by question: **fixed 14, broke 2, still wrong 13** (15/144 wrong).
The big win is evidence: it now quotes the exact sentence almost every time (65% → 99%).
What's left is mostly number reasoning: pack-year math, mean arterial pressure, "at least"/"inclusive"
boundaries, G4P2022 notation, and maternal uncle vs. first-degree relative. Both "broke" cases are pack-year math.
Val (97.5%) scored higher than test (89.6%) because the test pile holds the hand-written gold edge cases.

Side by side, every test question: [`outputs/qwen/side_by_side.xlsx`](outputs/qwen/side_by_side.xlsx), [`outputs/llama/side_by_side.xlsx`](outputs/llama/side_by_side.xlsx)
(Summary tab: scores + by category; Questions tab: plain vs. tuned right/wrong per question, filterable).
Rebuild with `python3 scripts/make_spreadsheet.py qwen` (or `llama`).

Lambda setup note: after `pip install unsloth`, also run
`pip install --upgrade "torchvision>=0.29.0" torchaudio "numpy>=2" pandas scipy scikit-learn pyarrow`, then restart the kernel.

Reproduce: `python3 scripts/run_exam.py qwen2.5:7b-instruct outputs/qwen/baseline_replies.jsonl`
then `python3 scripts/score.py outputs/qwen/baseline_replies.jsonl outputs/qwen/baseline.json`
(tuned: `ollama create qwen-tuned -f outputs/qwen/Modelfile`, then the same two commands with `qwen-tuned` / `tuned_*`)
