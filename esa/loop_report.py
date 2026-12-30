"""Write results/LOOP.md from loop.jsonl and loop_final.json."""
import json
from .experiment import RESULTS

rows = [json.loads(l) for l in (RESULTS / "loop.jsonl").open()]
f = json.loads((RESULTS / "loop_final.json").read_text())
pm = lambda v: f"{v[0]:.3f} ± {v[1]:.3f}"
gap = lambda d: f"{d['gain']:+.3f} ({d['interval'][0]:+.3f} to {d['interval'][1]:+.3f})"
o = ["# Learning from failures: the loop", "", "The rules were fixed in advance in `LOOP_RULES.md`. Only training events with cross-validation were used. The loop stopped after three rounds in a row without a real gain. The model is unchanged.", "",
     "## Every attempt", "", "Five seeds (20 to 24), against the current model. Counts are averages per run, and intervals are 95%, from resampling events.", "",
     "| Round | Change | Failure group it targets | F2 before → after | F2 gain | Recall gain | Caught | False alarms | Kept |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    b, a = r["before"], r["after"]
    o.append(f"| {r['round']} | {r['change']} | {r['target']} | {b['f2'][0]:.3f} → {a['f2'][0]:.3f} | {gap(r['gain']['f2'])} | {gap(r['gain']['recall'])} | {b['tp'][0]:.1f} → {a['tp'][0]:.1f} | {b['fp'][0]:.1f} → {a['fp'][0]:.1f} | {'Yes' if r['kept'] else 'No'} |")
o += ["", "Why each was tried and rejected:", "",
      "1. The eight inputs all describe risk, while tracking quality and orbit height separate real risks from fading ones better near the line. Choosing inputs near the line cut false alarms but lost more risky events than it saved.",
      f"2. {rows[1]['note']} Showing it more of them made the alerts stricter and less steady between seeds.",
      f"3. {rows[2]['note']} Rescaling improved the ranking (PR-AUC) but the alerts caught fewer risky events.", "",
      "All three raised average PR-AUC a little. None improved the alerts, which is what the rules measure.", "",
      f"## Ten new seeds ({f['seeds'][0]} to {f['seeds'][-1]})", "", f"{f['events']:,} events, {f['high_risk']} high risk. Always answering \"safe\" scores {f['always_safe_accuracy']:.1%} accuracy and catches nothing.", "",
      "| Method | Accuracy | Recall | Precision | F2 | PR-AUC | Caught | Missed | False alarms |", "|---|---|---|---|---|---|---|---|---|",
      f"| Always safe | {f['always_safe_accuracy']:.3f} | 0.000 | none | 0.000 | {1 - f['always_safe_accuracy']:.3f} | 0 | {f['high_risk']} | 0 |"]
for k, v in f["scores"].items():
    o.append(f"| {k} | {pm(v['accuracy'])} | {pm(v['recall'])} | {pm(v['precision'])} | {pm(v['f2'])} | {pm(v['pr_auc'])} | {v['tp'][0]:.1f} | {v['fn'][0]:.1f} | {v['fp'][0]:.1f} |")
o += ["", "## What the quantum part adds", "", "Current model (rule + quantum) minus each alternative:", "", "| Alternative | F2 | Recall | Precision |", "|---|---|---|---|"]
for k, d in f["current_minus"].items(): o.append(f"| {k} | {gap(d['f2'])} | {gap(d['recall'])} | {gap(d['precision'])} |")
m = f["missed_by_every_method"]
o += ["", "## Is the limit the data?", "", f"{m['count']} risky events were missed by every method in most runs. Their latest risks two days ahead (powers of ten): {', '.join(map(str, m['latest_risk']))}.", "",
      "Training on part of the events (seeds 20 to 24):", "", "| Model, share of training events | F2 | Recall | PR-AUC |", "|---|---|---|---|"]
for k, v in f["learning_curve"].items(): o.append(f"| {k} | {pm(v['f2'])} | {pm(v['recall'])} | {pm(v['pr_auc'])} |")
o += ["", "Reading: partly. Six risky events looked very safe two days ahead and no method here catches them, so the warnings themselves hide them. With 66 risky events, only gains of about 0.04 in F2 can be told from noise. But the current model scored the same F2 on two thirds of the events as on all of them, so more of the same data may not help it much. In this cross-validation XGBoost also gets more out of the same warnings, though it did not beat the rule on the 599 events opened in round 2. So part of the limit is the quantum model.", ""]
(RESULTS / "LOOP.md").write_text("\n".join(o) + "\n")
