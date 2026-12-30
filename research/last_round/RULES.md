# Last round: rules, written before any run (2026-12-30)

The earlier verdict (RED) and everything in `research/results/` stay frozen. This is a new, separate round, asked for by the project owner, and the last one.

**Never used:** the ESA test set and the 599 events whose last warning came 1 to 2 days ahead. The 599 are kept out of training and pre-training too, although section 2a would allow removed events.

**Scoring:** only the original 8,293 events at the 2-day cutoff, same nested folds as before. All samples of an event stay in its fold. Extra samples are for fitting only, never for early stopping, thresholds or scoring.

**Extra samples.** From each fitting event, one sample per cutoff 2, 3, 4 and 5 days before approach, when it has a warning that early. Removed events (other than the 599) are aimed at their own last warning: one sample at each of 2, 3 and 4 days before that warning, or 1 day if there is nothing earlier. Their target is the risk in that last warning. Repeats of the same warning are dropped. Models are told how far ahead the target is.

**Stage A, 3 seeds (20 to 22): what the model learns.** V1 circuit, its classical twin and, where it makes sense, XGBoost:
A1 more cutoffs; A2 more cutoffs and removed events; A3 as A2, learning yes/no and the risk value together; A4 as A2, learning only the risk value; A5 pre-training on the next warning's risk, then original data; A6 as A5, then the A2 data. XGBoost: A1, A2, A4 (it has no two-target or pre-training form).
Each family takes its own best setting by mean F2 into stage B, the original data included as an option.

**Stage B, same 3 seeds: the quantum model.** Every design uses the quantum family's best data from stage A, and every twin uses the same data as its design.
B1 circuit corrects XGBoost (out-of-fold logits); B2 boosted ensemble of 16 four-qubit circuits covering all 113 features; B3 distillation from XGBoost's out-of-fold probabilities plus true labels; B4 fixed random circuits with many simple measurements and a trained linear readout (reservoir / post-variational); B5 QBoost: 32 small circuits, a QUBO picks the team (solved by simulated annealing on a normal computer).

**Final, 10 new seeds (40 to 49).** The two quantum variants with the highest mean F2 across A and B, with their twins, the rule, the tuned rule, XGBoost on original data and XGBoost with its best extra data. "Best XGBoost" is the one with the higher screening F2, chosen before the final.

**Reading it.** Paired event bootstrap, 95%. Better if the whole interval of the F2 difference is above zero, worse if below, otherwise a tie. The number of variants tried is reported, since the best of many looks better than it is. The 66 risky events are the same in every seed.

**Stop.** No further tuning after the final, whatever it shows.
