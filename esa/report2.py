"""Write results/ROUND2.md from the recorded files, so no number is typed by hand."""
import json
from .experiment import RESULTS

rows = [json.loads(l) for l in (RESULTS / "improvements.jsonl").open()]
cv, new = (json.loads((RESULTS / f).read_text()) for f in ("confirmation.json", "unused_test.json"))
pm = lambda m, s: f"{m:.3f} ± {s:.3f}"
g = lambda d: f"{d['gain']:+.3f} ({d['interval'][0]:+.3f} to {d['interval'][1]:+.3f})"
o = ["# Accuracy work, second round", "",
     "Choices used cross-validation on ESA training events only. The first-round test set was already used, so no new score was computed on it. Every run, good or bad, is in `improvements.jsonl`.", "",
     "## Unused events, opened once", "",
     f"{new['events']} events, {new['high_risk']} high risk. Their last warning came 1 to 2 days before the approach, so their labels are less certain than usual. The models and success rule were committed first (`SUCCESS_RULE.md`). Averages of {new['runs']} runs ± spread between runs. The F2 interval comes from resampling events.", "",
     "| Method | Caught | Missed | False alarms | Recall | Precision | F2 | F2 95% interval | PR-AUC | Majority vote: caught / missed / false alarms |", "|---|---|---|---|---|---|---|---|---|---|"]
for k, v in new["scores"].items():
    m = v["majority"]
    o.append(f"| {k} | {v['caught'][0]:.1f} | {v['missed'][0]:.1f} | {v['false_alarms'][0]:.1f} | {pm(*v['recall'])} | {pm(*v['precision'])} | {pm(*v['f2'])} | {v['interval']['f2'][0]:.3f} to {v['interval']['f2'][1]:.3f} | {pm(*v['pr_auc'])} | {m['caught']} / {m['missed']} / {m['false_alarms']} |")
o += ["", "Difference in F2 with its 95% interval. An interval that includes zero means within noise.", "", "| Comparison | Unused events | Training events, 10 new seeds |", "|---|---|---|"]
for k in new["quantum_after_minus"]:
    o.append(f"| Quantum after minus {k} | {g(new['quantum_after_minus'][k]['f2'])} | {g(cv['quantum_after_minus'][k]['f2'])} |")
o.append(f"| XGBoost (all features) after minus Rule | {g(new['xgboost_after_minus_rule']['f2'])} | {g(cv['xgboost_after_minus_rule']['f2'])} |")
o += ["", "## Confirmation on training events, seeds 5 to 14", "", f"{cv['events']:,} events, {cv['high_risk']} high risk.", "",
      "| Method | Caught | Missed | False alarms | Recall | Precision | F2 | PR-AUC |", "|---|---|---|---|---|---|---|---|"]
for k, v in cv["scores"].items():
    o.append(f"| {k} | {v['tp'][0]:.1f} | {v['fn'][0]:.1f} | {v['fp'][0]:.1f} | {pm(*v['recall'])} | {pm(*v['precision'])} | {pm(*v['f2'])} | {pm(*v['pr_auc'])} |")
o += ["", "## Every idea, one at a time (seeds 0 to 4)", "", "| Model | Step | Recall | Precision | F2 | PR-AUC |", "|---|---|---|---|---|---|"]
for r in rows:
    if r["stage"] == "explore":
        o.append(f"| {r['model']} | {r['step']} | {pm(r['recall'], r['recall_sd'])} | {pm(r['precision'], r['precision_sd'])} | {pm(r['f2'], r['f2_sd'])} | {pm(r['pr_auc'], r['pr_auc_sd'])} |")
o += ["", "\"0 pooled threshold\" averages four inner models and sets the threshold on all their out-of-fold scores. The smooth F2 loss needs a gradient-trained network, so it was tried only on the quantum model and the neural network.", ""]
(RESULTS / "ROUND2.md").write_text("\n".join(o))
