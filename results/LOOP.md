# Learning from failures: the loop

The rules were fixed in advance in `LOOP_RULES.md`. Only training events with cross-validation were used. The loop stopped after three rounds in a row without a real gain. The model is unchanged.

## Every attempt

Five seeds (20 to 24), against the current model. Counts are averages per run, and intervals are 95%, from resampling events.

| Round | Change | Failure group it targets | F2 before → after | F2 gain | Recall gain | Caught | False alarms | Kept |
|---|---|---|---|---|---|---|---|---|
| 1 | choose the 8 inputs among near-line events | above the line, risk later fell | 0.424 → 0.416 | -0.008 (-0.041 to +0.025) | -0.058 (-0.114 to -0.004) | 46.0 → 42.2 | 232.6 → 201.0 | No |
| 2 | half of the safe training samples are safe events that looked risky | above the line, risk later fell | 0.424 → 0.390 | -0.034 (-0.069 to -0.003) | -0.088 (-0.144 to -0.038) | 46.0 → 40.2 | 232.6 → 210.2 | No |
| 3 | scale the inputs to events near the line | above the line, risk later fell | 0.424 → 0.403 | -0.021 (-0.059 to +0.015) | -0.064 (-0.131 to -0.003) | 46.0 → 41.8 | 232.6 → 212.8 | No |

Why each was tried and rejected:

1. The eight inputs all describe risk, while tracking quality and orbit height separate real risks from fading ones better near the line. Choosing inputs near the line cut false alarms but lost more risky events than it saved.
2. Only about 3% of safe samples came from this group, so training hardly saw them. Showing it more of them made the alerts stricter and less steady between seeds.
3. Among events near the line the latest risk turned its qubit by only 6 degrees, against 97 degrees over all events, so the circuit could not tell them apart. Rescaling improved the ranking (PR-AUC) but the alerts caught fewer risky events.

All three raised average PR-AUC a little. None improved the alerts, which is what the rules measure.

## Ten new seeds (30 to 39)

8,293 events, 66 high risk. Always answering "safe" scores 99.2% accuracy and catches nothing.

| Method | Accuracy | Recall | Precision | F2 | PR-AUC | Caught | Missed | False alarms |
|---|---|---|---|---|---|---|---|---|
| Always safe | 0.992 | 0.000 | none | 0.000 | 0.008 | 0 | 66 | 0 |
| Rule | 0.966 ± 0.000 | 0.712 ± 0.000 | 0.153 ± 0.000 | 0.411 ± 0.000 | 0.221 ± 0.011 | 47.0 | 19.0 | 261.0 |
| Rule, tuned threshold (hybrid without its quantum part) | 0.966 ± 0.000 | 0.727 ± 0.021 | 0.153 ± 0.002 | 0.416 ± 0.008 | 0.221 ± 0.011 | 48.0 | 18.0 | 264.7 |
| Rule + quantum (current model) | 0.970 ± 0.002 | 0.662 ± 0.053 | 0.162 ± 0.004 | 0.409 ± 0.016 | 0.255 ± 0.013 | 43.7 | 22.3 | 225.8 |
| Quantum alone | 0.973 ± 0.004 | 0.579 ± 0.064 | 0.166 ± 0.015 | 0.383 ± 0.019 | 0.290 ± 0.011 | 38.2 | 27.8 | 195.5 |
| Rule + neural network | 0.971 ± 0.003 | 0.642 ± 0.062 | 0.166 ± 0.011 | 0.407 ± 0.025 | 0.262 ± 0.009 | 42.4 | 23.6 | 213.5 |
| Rule + logistic regression | 0.967 ± 0.001 | 0.697 ± 0.037 | 0.154 ± 0.005 | 0.408 ± 0.014 | 0.246 ± 0.010 | 46.0 | 20.0 | 253.2 |
| XGBoost, 8 features | 0.975 ± 0.000 | 0.644 ± 0.036 | 0.189 ± 0.007 | 0.435 ± 0.019 | 0.291 ± 0.021 | 42.5 | 23.5 | 182.3 |
| XGBoost, all features | 0.977 ± 0.001 | 0.680 ± 0.022 | 0.206 ± 0.004 | 0.466 ± 0.010 | 0.378 ± 0.020 | 44.9 | 21.1 | 173.2 |

## What the quantum part adds

Current model (rule + quantum) minus each alternative:

| Alternative | F2 | Recall | Precision |
|---|---|---|---|
| Rule | -0.002 (-0.045 to +0.042) | -0.050 (-0.127 to +0.028) | +0.010 (-0.007 to +0.027) |
| Rule, tuned threshold (hybrid without its quantum part) | -0.007 (-0.043 to +0.029) | -0.065 (-0.131 to -0.003) | +0.009 (-0.006 to +0.024) |
| Quantum alone | +0.026 (+0.000 to +0.052) | +0.083 (+0.046 to +0.124) | -0.004 (-0.015 to +0.009) |
| Rule + neural network | +0.002 (-0.015 to +0.020) | +0.020 (-0.007 to +0.050) | -0.004 (-0.011 to +0.003) |
| Rule + logistic regression | +0.001 (-0.015 to +0.016) | -0.035 (-0.061 to -0.010) | +0.009 (+0.002 to +0.015) |
| XGBoost, 8 features | -0.025 (-0.063 to +0.013) | +0.018 (-0.040 to +0.079) | -0.027 (-0.046 to -0.008) |
| XGBoost, all features | -0.057 (-0.106 to -0.006) | -0.018 (-0.096 to +0.060) | -0.044 (-0.069 to -0.020) |

## Is the limit the data?

13 risky events were missed by every method in most runs. Their latest risks two days ahead (powers of ten): -18.33, -16.35, -14.42, -12.24, -11.19, -11.02, -7.43, -7.26, -7.24, -6.91, -6.73, -6.35, -6.32.

Training on part of the events (seeds 20 to 24):

| Model, share of training events | F2 | Recall | PR-AUC |
|---|---|---|---|
| Rule + quantum, 0.33 | 0.395 ± 0.025 | 0.609 ± 0.047 | 0.269 ± 0.014 |
| Rule + quantum, 0.67 | 0.424 ± 0.022 | 0.673 ± 0.056 | 0.264 ± 0.017 |
| Rule + quantum, all | 0.424 ± 0.013 | 0.697 ± 0.034 | 0.260 ± 0.012 |
| XGBoost, all features, 0.33 | 0.456 ± 0.013 | 0.709 ± 0.025 | 0.328 ± 0.013 |
| XGBoost, all features, 0.67 | 0.449 ± 0.009 | 0.676 ± 0.023 | 0.386 ± 0.015 |
| XGBoost, all features, all | 0.465 ± 0.021 | 0.676 ± 0.031 | 0.399 ± 0.026 |

Reading: partly. Six risky events looked very safe two days ahead and no method here catches them, so the warnings themselves hide them. With 66 risky events, only gains of about 0.04 in F2 can be told from noise. But the current model scored the same F2 on two thirds of the events as on all of them, so more of the same data may not help it much. In this cross-validation XGBoost also gets more out of the same warnings, though it did not beat the rule on the 599 events opened in round 2. So part of the limit is the quantum model.

