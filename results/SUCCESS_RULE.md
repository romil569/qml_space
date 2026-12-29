# Final models and success rule for the 599 unused events

Written and committed before the unused events were opened. Nothing below may change afterwards.

## The events
ESA training events with a warning at least 2 days ahead whose last warning came 1 to 2 days before closest approach. The first round left them out because their outcome is less certain: the risk could still have changed after that last warning. We counted them (599, with 27 at high risk) when planning. No model, threshold or choice has used them.

## Final models
Each is trained on the 8,293 ordinary training events with 10 seeds. Each run averages four networks or trees from four inner folds, and its threshold comes only from out-of-fold training scores.

| Model | Final recipe |
|---|---|
| Rule | Alert when the latest risk is 10^-6 or higher |
| Quantum | Same 8-qubit, 3-layer circuit and 8 features. Starts from the latest risk and learns a correction. Threshold pooled over all inner folds |
| Neural network | Same 8 features. Alerts when both the rule and the network do. Pooled threshold |
| Logistic regression | Same 8 features. Alerts when both the rule and the model do. Pooled threshold |
| SVM | Same 8 features plus the latest risk as its starting point. Pooled threshold |
| XGBoost, 8 features | Platt calibration, threshold from the calibrated probabilities |
| XGBoost, all features | Platt calibration, threshold from the calibrated probabilities |

"Before" means the first-round decision step: one model, with its threshold from a single fold. Exact settings are in `confirmation.json`, and the code is `esa/unused_test.py`.

## Success rule
Main score: F2, averaged over the 10 runs. Intervals: 95%, from 10,000 resamples of the events, comparing the methods on the same resamples.

1. **The new quantum model improves on the old one** only if the whole interval for its F2 gain is above zero.
2. **The quantum model beats the rule** only if the whole interval for F2 (quantum minus rule) is above zero.
3. **It beats a classical model** only by the same test against that model's "after" version.
4. **XGBoost with all features beats the rule** only by the same test.
5. If an interval includes zero, the result is "within noise", whichever average is higher.

We also report recall, precision, PR-AUC and the raw counts: risky events caught, risky events missed and false alarms. Counts are given as the average of the 10 runs and for a majority vote of the runs.

With only 27 risky events, most differences are likely to be within noise. The events are opened once, and the result is reported whatever it is.
