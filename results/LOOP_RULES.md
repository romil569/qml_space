# Rules for the failure loop

Written and committed before round 1.

- **Data:** the 8,293 ordinary ESA training events (66 high risk), with the same nested cross-validation as round 2 (`esa/improve.py`). The old test set and the 599 once-unused events are not read: no failure from them guides a change, and no new score is computed on them.
- **Each round:** collect held-out misses and false alarms from the current model over seeds 20 to 24, group them by cause, make one change aimed at the biggest group that a change could plausibly fix, and rerun the same 5 seeds.
- **Keep a change only if** all three hold against the current model:
  1. the 95% interval of the gain in F2 or in recall, from resampling events, is wholly above zero;
  2. that gain is also larger than its own spread over the 5 seeds (mean above one standard deviation of the paired gains);
  3. false alarms rise by no more than 10%.
- **Stop** after 3 rounds in a row without a kept change, or after 10 rounds.
- **Every attempt is logged** in `loop.jsonl` and `LOOP.md`, kept or not, with the reason.
- **Afterwards:** the final model is rerun on 10 new seeds (30 to 39) next to the rule, "always safe", the classical models, and versions of itself with the quantum part removed or replaced by a classical part of the same role.
- **Known limit, stated in advance:** all rounds reuse the same 66 risky events. New seeds reshuffle them but do not add any, so repeated rounds can still fit their quirks. Only new events could rule that out.
