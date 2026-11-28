# Fine-Tuning Open LLMs for Clinical Trial Screening

I fine-tuned two open-source models, **Qwen2.5-7B** (Alibaba) and **Llama 3.1 8B** (Meta), with QLoRA
to screen patients against clinical trial rules, then tested them on 144 held-out questions they never trained on.
Both improved by about 8 points and ended up tied at **~90% right**, with exact evidence quotes going from
37–65% to **~98%**. Total GPU cost for both runs: **$1.58**.

All patient notes are fake. No real patient data is used anywhere in this project.

## Results

| Model (144 test questions) | Valid JSON | Right answer | Real evidence | Exact evidence |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct, plain | 100.0% | 81.2% | 97.2% | 65.3% |
| Qwen2.5-7B-Instruct, **fine-tuned** | 100.0% | **89.6%** | **100.0%** | **98.6%** |
| Llama 3.1 8B Instruct, plain | 100.0% | 82.6% | 97.2% | 37.5% |
| Llama 3.1 8B Instruct, **fine-tuned** | 100.0% | **90.3%** | **100.0%** | **97.9%** |

- **Training beat model choice.** The same data and settings lifted both models by ~8 points; they finished one question apart (130 vs. 129).
- **Fine-tuning fixes habits fast.** The prompt always asked for "the exact sentence", but plain Llama quoted fragments 62% of the time. After training, both quote the full sentence ~98% of the time.
- **Number reasoning is the shared weak spot.** Most remaining misses are inclusive ranges, exact cutoffs, pack-year math and mean arterial pressure. 9 questions stump both tuned models.
- **The test was fair.** All four models took the same exam the same way: Ollama on a MacBook Air, 4-bit, temperature 0, same prompt, same grading script.

Every question, plain vs. tuned, right or wrong: [`outputs/qwen/side_by_side.xlsx`](outputs/qwen/side_by_side.xlsx), [`outputs/llama/side_by_side.xlsx`](outputs/llama/side_by_side.xlsx)

Full write-ups: [Qwen](https://claude.ai/artifact/SVJjUo6HaTRmVK9FrEHff3) · [Llama](https://claude.ai/artifact/PTmXAkqEdnUYvfxUq3ZDUV) · [Qwen vs. Llama](https://claude.ai/artifact/Sucm7BDPogqMir4H5y7XBd)

## The task

The model reads one eligibility rule and one short patient note, decides if the patient meets the rule,
and quotes the sentence that proves it.

- **Input:** a rule (e.g. "Does not currently smoke") + a patient note
- **Output:** strict JSON `{"answer": "yes" | "no", "evidence": "<exact sentence copied from the note>"}`

Example: note "62-year-old male. Diagnosed with Type 2 diabetes in 2022. Non-smoker." + rule "Does not currently smoke"
→ `{"answer": "yes", "evidence": "Non-smoker."}`

**Graded four ways:** valid JSON (nothing but the JSON), right answer (yes/no matches the key), real evidence
(the quote appears in the note, nothing made up) and exact evidence (it quotes the same full sentence as the key).

## How it was done

1. **Built the data.** 792 examples: 30 hand-written "gold" edge cases plus batches generated with ChatGPT and Claude.
   Every answer was reviewed by hand; the set is ~50/50 yes/no. `validate.py` checks fields, duplicates and that
   the evidence really appears in the note.
2. **Split it with no leakage.** 568 train / 80 validation / 144 test. Similar rules (e.g. all smoking rules) are
   grouped so a topic never lands in two piles; all gold examples go to test; test is never trained on (`split.py`).
3. **Measured the plain models first (baseline).** Each model answered all 144 test questions locally in Ollama.
4. **Dry run.** The training recipe on tiny Qwen2.5-0.5B on a free Colab T4 GPU, to prove the pipeline before paying for a GPU.
5. **Trained with QLoRA.** On one rented NVIDIA RTX A6000 (Lambda Cloud, $1.09/hr) with Unsloth + TRL: the 4-bit base
   model stays frozen and a small LoRA add-on (~42M parameters, 0.5%) is trained, only on the answer part of each example.
   2 epochs, learning rate 2e-4, LoRA r=16. Training took ~2 minutes per model.
6. **Exported and re-tested.** Merged the add-on, exported a 4-bit GGUF (~4.5 GB), loaded it into Ollama, and gave
   it the exact same exam. Unsloth's default sampling settings were removed so tuned and plain models ran identically.

| | Qwen2.5-7B | Llama 3.1 8B |
|---|---|---|
| Trained parameters (LoRA) | 40M of 7.6B (0.53%) | 42M of 8.0B (0.52%) |
| Training steps / time | 222 steps, ~2 min | 120 steps, 1 min 59 s |
| Best validation loss | step 100 | step 80 |
| Practice quiz (val): right / exact | 97.5% / 80.0% | 98.8% / 93.8% |
| GPU session cost | $1.02 | $0.56 |

Validation loss bottomed out partway through the second epoch for both, so one epoch is likely enough.

## Repo layout

- `data/`: `gold/` hand-written edge cases, `raw/` labeled batches by source, `train.jsonl` / `val.jsonl` / `test.jsonl`
- `scripts/`: small single-purpose scripts, shared by both models
  - `common.py`: the prompt and helpers · `add_batch.py`: validate + dedupe a batch · `validate.py`: check a file
  - `split.py`: group similar rules, deal whole groups into train/val/test
  - `run_exam.py`: send the test to a model in Ollama · `score.py`: grade the replies
  - `make_spreadsheet.py`: side-by-side spreadsheet · `peek_model.py`: look inside a GGUF file
- `notebooks/`: `dry_run.ipynb`, `qwen/train_7b.ipynb`, `llama/train_llama.ipynb` (run on the GPU)
- `outputs/qwen/`, `outputs/llama/`: each model's exam replies, scores, Ollama Modelfile and spreadsheet
  (the GGUF model files stay local; they're too big for git)

## Reproduce

Needs [Ollama](https://ollama.com) and Python 3 (`pip install -r requirements.txt`).

```bash
# Baseline (plain model)
ollama pull llama3.1:8b
python3 scripts/run_exam.py llama3.1:8b outputs/llama/baseline_replies.jsonl
python3 scripts/score.py outputs/llama/baseline_replies.jsonl outputs/llama/baseline.json

# Fine-tuned: run notebooks/llama/train_llama.ipynb on a GPU, put the .gguf in outputs/llama/, then
ollama create llama-tuned -f outputs/llama/Modelfile
python3 scripts/run_exam.py llama-tuned outputs/llama/tuned_replies.jsonl
python3 scripts/score.py outputs/llama/tuned_replies.jsonl outputs/llama/tuned.json
python3 scripts/make_spreadsheet.py llama
```

Same for Qwen with `qwen2.5:7b-instruct` / `qwen-tuned` and `outputs/qwen/`.
On Lambda's preinstalled image, the notebook's install step also upgrades torchvision and NumPy; restart the kernel after it.

## Next steps

- More training examples focused on numbers and boundaries, or having the model write out its math before answering
- A one-epoch rerun to confirm the second pass adds nothing

## Tools

Qwen2.5-7B-Instruct, Llama 3.1 8B Instruct, Unsloth, TRL, Hugging Face, Lambda Cloud, Google Colab, Jupyter, Ollama, Python.
Built with Claude Code as an AI pair programmer. Llama 3.1 is licensed under the Llama 3.1 Community License (Meta).
