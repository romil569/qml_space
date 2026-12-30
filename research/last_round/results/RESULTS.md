# Last round: results

Best system: XGBoost on the original data. No quantum design beat its classical twin or XGBoost beyond noise.

28 variants were screened, 11 of them new quantum ones. The original V1 circuit had the second highest quantum screening score, so the extra data, the risk-value target and the pre-training did not help it.

## Final, seeds 40 to 49

| Model | F2 (95% interval) | Recall | Precision | Caught of 66 | False alarms | Accuracy |
|---|---|---|---|---|---|---|
| Latest-risk rule | 0.411 ± 0.000 (0.328 to 0.486) | 0.712 | 0.153 | 47.0 | 261.0 | 96.62% |
| Rule, tuned threshold | 0.413 ± 0.010 (0.336 to 0.484) | 0.718 | 0.153 | 47.4 | 262.2 | 96.61% |
| XGBoost, original data | 0.461 ± 0.023 (0.375 to 0.538) | 0.661 | 0.209 | 43.6 | 165.6 | 97.73% |
| XGBoost, extra data | 0.464 ± 0.016 (0.369 to 0.550) | 0.573 | 0.265 | 37.8 | 105.2 | 98.39% |
| B1 corrects XGBoost [quantum] | 0.437 ± 0.024 (0.358 to 0.510) | 0.655 | 0.194 | 43.2 | 186.4 | 97.48% |
| B1 corrects XGBoost [twin] | 0.413 ± 0.042 (0.340 to 0.480) | 0.570 | 0.202 | 37.6 | 152.0 | 97.82% |
| B5 QBoost team [quantum] | 0.409 ± 0.016 (0.331 to 0.482) | 0.659 | 0.163 | 43.5 | 223.7 | 97.03% |
| B5 QBoost team [twin] | 0.412 ± 0.010 (0.334 to 0.484) | 0.659 | 0.165 | 43.5 | 220.7 | 97.07% |

## F2 differences

| Quantum design | Against | Difference (95% interval) | Reading |
|---|---|---|---|
| B1 corrects XGBoost [quantum] | Latest-risk rule | +0.026 (-0.015 to +0.067) | tie |
| B1 corrects XGBoost [quantum] | Rule, tuned threshold | +0.024 (-0.015 to +0.061) | tie |
| B1 corrects XGBoost [quantum] | XGBoost, original data | -0.024 (-0.061 to +0.015) | tie |
| B1 corrects XGBoost [quantum] | XGBoost, extra data | -0.028 (-0.079 to +0.028) | tie |
| B1 corrects XGBoost [quantum] | B1 corrects XGBoost [twin] | +0.024 (-0.003 to +0.050) | tie |
| B5 QBoost team [quantum] | Latest-risk rule | -0.001 (-0.037 to +0.035) | tie |
| B5 QBoost team [quantum] | Rule, tuned threshold | -0.004 (-0.034 to +0.026) | tie |
| B5 QBoost team [quantum] | XGBoost, original data | -0.051 (-0.100 to +0.000) | tie |
| B5 QBoost team [quantum] | XGBoost, extra data | -0.055 (-0.119 to +0.012) | tie |
| B5 QBoost team [quantum] | B5 QBoost team [twin] | -0.003 (-0.014 to +0.009) | tie |

## Screening, seeds 20 to 22 (every variant)

| Variant | Family | F2 | Recall | Precision | False alarms |
|---|---|---|---|---|---|
| A0 original data | quantum | 0.429 ± 0.011 | 0.702 | 0.168 | 230 |
| A0 original data | twin | 0.405 ± 0.023 | 0.626 | 0.168 | 205 |
| A0 original data | xgb | 0.473 ± 0.022 | 0.687 | 0.211 | 170 |
| A1 more cutoffs | quantum | 0.407 ± 0.022 | 0.636 | 0.167 | 211 |
| A1 more cutoffs | twin | 0.384 ± 0.008 | 0.596 | 0.159 | 209 |
| A1 more cutoffs | xgb | 0.466 ± 0.018 | 0.581 | 0.260 | 109 |
| A2 + removed events | quantum | 0.411 ± 0.007 | 0.662 | 0.163 | 224 |
| A2 + removed events | twin | 0.409 ± 0.020 | 0.646 | 0.166 | 214 |
| A2 + removed events | xgb | 0.425 ± 0.012 | 0.586 | 0.203 | 152 |
| A3 yes/no and risk value | quantum | 0.425 ± 0.017 | 0.692 | 0.167 | 227 |
| A3 yes/no and risk value | twin | 0.413 ± 0.019 | 0.667 | 0.164 | 224 |
| A4 risk value only | quantum | 0.396 ± 0.022 | 0.657 | 0.154 | 239 |
| A4 risk value only | twin | 0.399 ± 0.008 | 0.677 | 0.151 | 251 |
| A4 risk value only | xgb | 0.385 ± 0.005 | 0.556 | 0.173 | 175 |
| A5 pre-trained, original data | quantum | 0.408 ± 0.006 | 0.652 | 0.164 | 220 |
| A5 pre-trained, original data | twin | 0.402 ± 0.009 | 0.641 | 0.164 | 219 |
| A6 pre-trained, A2 data | quantum | 0.415 ± 0.003 | 0.652 | 0.170 | 211 |
| A6 pre-trained, A2 data | twin | 0.412 ± 0.012 | 0.667 | 0.163 | 226 |
| B1 corrects XGBoost | quantum | 0.436 ± 0.005 | 0.631 | 0.200 | 172 |
| B1 corrects XGBoost | twin | 0.450 ± 0.042 | 0.667 | 0.196 | 182 |
| B2 boosted 16 circuits | quantum | 0.416 ± 0.011 | 0.581 | 0.195 | 159 |
| B2 boosted 16 circuits | twin | 0.430 ± 0.020 | 0.571 | 0.217 | 137 |
| B3 distilled from XGBoost | quantum | 0.412 ± 0.019 | 0.646 | 0.168 | 211 |
| B3 distilled from XGBoost | twin | 0.407 ± 0.008 | 0.687 | 0.155 | 247 |
| B4 fixed random circuits | quantum | 0.395 ± 0.028 | 0.510 | 0.208 | 129 |
| B4 fixed random circuits | twin | 0.386 ± 0.040 | 0.500 | 0.203 | 130 |
| B5 QBoost team | quantum | 0.428 ± 0.027 | 0.682 | 0.172 | 216 |
| B5 QBoost team | twin | 0.389 ± 0.023 | 0.616 | 0.158 | 217 |

Reproduce: `python -m research.last_round.round` from the repository root (about 30 minutes on 4 cores).
