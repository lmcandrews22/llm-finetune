"""Build outputs/<model>/side_by_side.xlsx: every test question, did the plain and tuned model get it right?

Reads the two saved exam files (same 144 questions, same order).
Sheet "Summary": overall scores and a by-category table (all Excel formulas).
Sheet "Questions": one row per question, grouped by category, filterable.

Usage: python3 scripts/make_spreadsheet.py qwen   (or llama)
"""
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from common import load_jsonl
from score import parse_lenient

ROOT = Path(__file__).resolve().parent.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen"
NAME = {"qwen": "Qwen", "llama": "Llama"}[MODEL]
BASE = ROOT / f"outputs/{MODEL}/baseline_replies.jsonl"
TUNED = ROOT / f"outputs/{MODEL}/tuned_replies.jsonl"
OUT = ROOT / f"outputs/{MODEL}/side_by_side.xlsx"

# First match wins, so the order matters ("gestational hypertension" is pregnancy, "BMI for age" is BMI).
CATEGORIES = [
    ("Smoking & tobacco", ["smok", "tobacco", "pack-year"]),
    ("Pregnancy", ["pregnan", "gestational", "ivf", "ectopic"]),
    ("Weight & height", ["bmi", "height"]),
    ("Blood pressure", ["blood pressure", "hypertension", "arterial"]),
    ("Diabetes & insulin", ["diabet", "insulin"]),
    ("Cancer", ["cancer", "gleason", "her2", "lymph node", "stage iv"]),
    ("Heart attack & stroke", ["heart attack", "stroke"]),
    ("Kidney (eGFR)", ["egfr"]),
    ("Blood clotting (INR)", ["inr "]),
    ("Asthma", ["asthma"]),
    ("Age", ["age ", "years old", "younger than"]),
]

FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="1F2A44")
GREEN = PatternFill("solid", fgColor="D9F2E3")
RED = PatternFill("solid", fgColor="FBDADA")
BLUE = PatternFill("solid", fgColor="DCE3FB")
GOLD = PatternFill("solid", fgColor="FBEFCF")
THIN = Border(bottom=Side(style="thin", color="D9D9D9"))


def category(rule):
    low = rule.lower() + " "
    for name, words in CATEGORIES:
        if any(w in low for w in words):
            return name
    return "Other"


def judge(row):
    obj = parse_lenient(row["reply"]) or {}
    answer = str(obj.get("answer", "")).strip().lower()
    evidence = str(obj.get("evidence", "")).strip()
    right = "Right" if answer == row["answer"] else "Wrong"
    exact = "Yes" if evidence.rstrip(". ") == row["evidence"].strip().rstrip(". ") else "No"
    return answer or "?", right, exact


def header(ws, row, names, widths=None):
    for col, name in enumerate(names, 1):
        c = ws.cell(row, col, name)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = HEAD_FILL
        c.alignment = Alignment(vertical="center", wrap_text=True)
    if widths:
        for col, w in enumerate(widths, 1):
            ws.column_dimensions[ws.cell(1, col).column_letter].width = w


def main():
    base, tuned = load_jsonl(BASE), load_jsonl(TUNED)
    assert len(base) == len(tuned), "exam files have different lengths"
    rows = []
    for i, (b, t) in enumerate(zip(base, tuned), 1):
        assert (b["rule"], b["note"]) == (t["rule"], t["note"]), f"question {i} differs"
        _, br, be = judge(b)
        _, tr, te = judge(t)
        rows.append([i, category(b["rule"]), b["rule"], b["answer"], br, tr, be, te])

    cat_order = [name for name, _ in CATEGORIES] + ["Other"]
    rows.sort(key=lambda r: (cat_order.index(r[1]), r[2]))

    wb = Workbook()
    summary = wb.active
    summary.title = "Summary"
    qs = wb.create_sheet("Questions")

    # ---- Questions sheet ----
    cols = ["Q#", "Category", "Rule", "Correct answer", f"Plain {NAME}", f"Tuned {NAME}", "What changed",
            "Plain quoted exact sentence", "Tuned quoted exact sentence"]
    header(qs, 1, cols, [6, 22, 52, 10, 12, 12, 14, 14, 14])
    qs.row_dimensions[1].height = 32
    for r, (n, cat, rule, ans, br, tr, be, te) in enumerate(rows, 2):
        values = [n, cat, rule, ans, br, tr,
                  f'=IF(E{r}=F{r},IF(F{r}="Right","Both right","Still wrong"),IF(F{r}="Right","Fixed","Broke"))',
                  be, te]
        for col, v in enumerate(values, 1):
            c = qs.cell(r, col, v)
            c.font = Font(name=FONT)
            c.border = THIN
            c.alignment = Alignment(vertical="top", wrap_text=(col == 3),
                                    horizontal="left" if col in (2, 3) else "center")
    last = len(rows) + 1
    qs.freeze_panes = "A2"
    qs.auto_filter.ref = f"A1:I{last}"
    for rng in (f"E2:F{last}",):
        qs.conditional_formatting.add(rng, FormulaRule(formula=['E2="Right"'], fill=GREEN))
        qs.conditional_formatting.add(rng, FormulaRule(formula=['E2="Wrong"'], fill=RED))
    g = f"G2:G{last}"
    qs.conditional_formatting.add(g, FormulaRule(formula=['G2="Fixed"'], fill=BLUE, font=Font(name=FONT, bold=True)))
    qs.conditional_formatting.add(g, FormulaRule(formula=['G2="Broke"'], fill=RED, font=Font(name=FONT, bold=True)))
    qs.conditional_formatting.add(g, FormulaRule(formula=['G2="Still wrong"'], fill=GOLD))

    # ---- Summary sheet ----
    Q = f"Questions!$"
    summary["A1"] = f"Plain {NAME} vs. fine-tuned {NAME}: 144 test questions"
    summary["A1"].font = Font(name=FONT, bold=True, size=16)
    summary["A2"] = ("Same questions, same settings (Ollama, 4-bit, temperature 0). Neither model trained on them. "
                     "All patient notes are fake. Every number below is a formula over the Questions sheet.")
    summary["A2"].font = Font(name=FONT, italic=True, color="595959")

    header(summary, 4, ["Score", f"Plain {NAME}", f"Fine-tuned {NAME}"])
    overall = [
        ("Right yes/no answer", f'=COUNTIF({Q}E$2:$E${last},"Right")/COUNTA({Q}E$2:$E${last})',
         f'=COUNTIF({Q}F$2:$F${last},"Right")/COUNTA({Q}F$2:$F${last})'),
        ("Quoted the exact sentence", f'=COUNTIF({Q}H$2:$H${last},"Yes")/COUNTA({Q}H$2:$H${last})',
         f'=COUNTIF({Q}I$2:$I${last},"Yes")/COUNTA({Q}I$2:$I${last})'),
    ]
    for r, (label, a, b) in enumerate(overall, 5):
        summary.cell(r, 1, label)
        summary.cell(r, 2, a).number_format = "0.0%"
        summary.cell(r, 3, b).number_format = "0.0%"
        for col in range(1, 4):
            summary.cell(r, col).font = Font(name=FONT, bold=(col == 3))
            summary.cell(r, col).border = THIN

    summary["A8"] = "What fine-tuning changed"
    summary["A8"].font = Font(name=FONT, bold=True, size=12)
    header(summary, 9, ["Result", "Questions"])
    for r, (label, fill) in enumerate([("Fixed", BLUE), ("Broke", RED), ("Still wrong", GOLD), ("Both right", None)], 10):
        summary.cell(r, 1, label).font = Font(name=FONT)
        c = summary.cell(r, 2, f'=COUNTIF({Q}G$2:$G${last},A{r})')
        c.font = Font(name=FONT, bold=True)
        if fill:
            summary.cell(r, 1).fill = fill
        for col in (1, 2):
            summary.cell(r, col).border = THIN

    summary["A15"] = "By category (right answers)"
    summary["A15"].font = Font(name=FONT, bold=True, size=12)
    header(summary, 16, ["Category", "Questions", "Plain right", "Tuned right", "Fixed", "Broke", "Still wrong"])
    used = [c for c in cat_order if any(row[1] == c for row in rows)]
    used.sort(key=lambda c: (c == "Other", -sum(row[1] == c for row in rows)))
    for r, cat in enumerate(used, 17):
        cells = [cat,
                 f'=COUNTIF({Q}B$2:$B${last},A{r})',
                 f'=COUNTIFS({Q}B$2:$B${last},A{r},{Q}E$2:$E${last},"Right")',
                 f'=COUNTIFS({Q}B$2:$B${last},A{r},{Q}F$2:$F${last},"Right")',
                 f'=COUNTIFS({Q}B$2:$B${last},A{r},{Q}G$2:$G${last},"Fixed")',
                 f'=COUNTIFS({Q}B$2:$B${last},A{r},{Q}G$2:$G${last},"Broke")',
                 f'=COUNTIFS({Q}B$2:$B${last},A{r},{Q}G$2:$G${last},"Still wrong")']
        for col, v in enumerate(cells, 1):
            c = summary.cell(r, col, v)
            c.font = Font(name=FONT)
            c.border = THIN
            if col > 1:
                c.alignment = Alignment(horizontal="center")
    tr = 17 + len(used)
    summary.cell(tr, 1, "Total").font = Font(name=FONT, bold=True)
    for col in range(2, 8):
        L = summary.cell(16, col).column_letter
        c = summary.cell(tr, col, f"=SUM({L}17:{L}{tr - 1})")
        c.font = Font(name=FONT, bold=True)
        c.alignment = Alignment(horizontal="center")
    for col, w in zip("ABCDEFG", [30, 14, 16, 13, 10, 10, 12]):
        summary.column_dimensions[col].width = w
    summary.freeze_panes = "A4"

    wb.calculation.fullCalcOnLoad = True
    wb.save(OUT)

    # Plain-Python check of the numbers the formulas should show.
    fixed = sum(r[4] == "Wrong" and r[5] == "Right" for r in rows)
    broke = sum(r[4] == "Right" and r[5] == "Wrong" for r in rows)
    still = sum(r[4] == r[5] == "Wrong" for r in rows)
    pr = 100 * sum(r[4] == "Right" for r in rows) / len(rows)
    tr_ = 100 * sum(r[5] == "Right" for r in rows) / len(rows)
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(rows)} questions, {len(used)} categories")
    print(f"Expect: right {pr:.1f}% -> {tr_:.1f}%, fixed {fixed}, broke {broke}, still wrong {still}")


if __name__ == "__main__":
    main()
