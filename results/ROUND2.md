# Accuracy work, second round

Choices used cross-validation on ESA training events only. The first-round test set was already used, so no new score was computed on it. Every run, good or bad, is in `improvements.jsonl`.

## Unused events, opened once

599 events, 27 high risk. Their last warning came 1 to 2 days before the approach, so their labels are less certain than usual. The models and success rule were committed first (`SUCCESS_RULE.md`). Averages of 10 runs ± spread between runs. The F2 interval comes from resampling events.

| Method | Caught | Missed | False alarms | Recall | Precision | F2 | F2 95% interval | PR-AUC | Majority vote: caught / missed / false alarms |
|---|---|---|---|---|---|---|---|---|---|
| Rule | 23.0 | 4.0 | 8.0 | 0.852 ± 0.000 | 0.742 ± 0.000 | 0.827 ± 0.000 | 0.693 to 0.927 | 0.680 ± 0.000 | 23 / 4 / 8 |
| Quantum: before | 8.2 | 18.8 | 7.3 | 0.304 ± 0.126 | 0.597 ± 0.164 | 0.325 ± 0.121 | 0.186 to 0.457 | 0.477 ± 0.098 | 10 / 17 / 6 |
| Quantum: after | 14.6 | 12.4 | 12.0 | 0.541 ± 0.070 | 0.566 ± 0.090 | 0.541 ± 0.054 | 0.368 to 0.688 | 0.527 ± 0.029 | 14 / 13 / 9 |
| Neural network: before | 8.3 | 18.7 | 8.5 | 0.307 ± 0.113 | 0.528 ± 0.095 | 0.327 ± 0.109 | 0.180 to 0.468 | 0.444 ± 0.062 | 9 / 18 / 6 |
| Neural network: after | 20.5 | 6.5 | 6.0 | 0.759 ± 0.079 | 0.772 ± 0.020 | 0.761 ± 0.068 | 0.621 to 0.874 | 0.481 ± 0.042 | 21 / 6 / 6 |
| Logistic regression: before | 10.0 | 17.0 | 12.6 | 0.370 ± 0.229 | 0.480 ± 0.111 | 0.364 ± 0.199 | 0.243 to 0.475 | 0.462 ± 0.066 | 9 / 18 / 9 |
| Logistic regression: after | 20.9 | 6.1 | 6.1 | 0.774 ± 0.027 | 0.774 ± 0.008 | 0.774 ± 0.022 | 0.624 to 0.891 | 0.469 ± 0.008 | 21 / 6 / 6 |
| SVM: before | 9.9 | 17.1 | 10.2 | 0.367 ± 0.216 | 0.552 ± 0.126 | 0.370 ± 0.192 | 0.240 to 0.487 | 0.522 ± 0.073 | 11 / 16 / 10 |
| SVM: after | 19.7 | 7.3 | 8.1 | 0.730 ± 0.061 | 0.713 ± 0.039 | 0.724 ± 0.039 | 0.571 to 0.847 | 0.657 ± 0.003 | 19 / 8 / 7 |
| XGBoost, 8 features: before | 17.2 | 9.8 | 7.1 | 0.637 ± 0.187 | 0.703 ± 0.037 | 0.643 ± 0.165 | 0.505 to 0.756 | 0.658 ± 0.040 | 20 / 7 / 6 |
| XGBoost, 8 features: after | 19.6 | 7.4 | 6.9 | 0.726 ± 0.053 | 0.740 ± 0.023 | 0.728 ± 0.045 | 0.575 to 0.851 | 0.674 ± 0.034 | 21 / 6 / 6 |
| XGBoost, all features: before | 16.4 | 10.6 | 8.2 | 0.607 ± 0.188 | 0.705 ± 0.103 | 0.609 ± 0.159 | 0.470 to 0.731 | 0.698 ± 0.039 | 16 / 11 / 6 |
| XGBoost, all features: after | 19.6 | 7.4 | 8.7 | 0.726 ± 0.036 | 0.697 ± 0.059 | 0.719 ± 0.030 | 0.564 to 0.846 | 0.692 ± 0.026 | 19 / 8 / 6 |

Difference in F2 with its 95% interval. An interval that includes zero means within noise.

| Comparison | Unused events | Training events, 10 new seeds |
|---|---|---|
| Quantum after minus Rule | -0.286 (-0.436 to -0.154) | -0.006 (-0.048 to +0.038) |
| Quantum after minus Quantum: before | +0.216 (+0.129 to +0.306) | +0.042 (+0.010 to +0.075) |
| Quantum after minus Neural network: before | +0.214 (+0.113 to +0.323) | +0.042 (+0.007 to +0.078) |
| Quantum after minus Neural network: after | -0.220 (-0.338 to -0.119) | -0.012 (-0.047 to +0.025) |
| Quantum after minus Logistic regression: before | +0.177 (+0.085 to +0.267) | +0.049 (+0.020 to +0.080) |
| Quantum after minus Logistic regression: after | -0.233 (-0.363 to -0.122) | -0.005 (-0.039 to +0.031) |
| Quantum after minus SVM: before | +0.171 (+0.089 to +0.254) | +0.046 (+0.020 to +0.073) |
| Quantum after minus SVM: after | -0.183 (-0.293 to -0.092) | -0.010 (-0.039 to +0.018) |
| Quantum after minus XGBoost, 8 features: before | -0.102 (-0.215 to -0.001) | -0.003 (-0.037 to +0.033) |
| Quantum after minus XGBoost, 8 features: after | -0.187 (-0.323 to -0.068) | -0.030 (-0.066 to +0.011) |
| Quantum after minus XGBoost, all features: before | -0.068 (-0.216 to +0.070) | -0.021 (-0.074 to +0.036) |
| Quantum after minus XGBoost, all features: after | -0.178 (-0.343 to -0.023) | -0.056 (-0.109 to +0.000) |
| XGBoost (all features) after minus Rule | -0.108 (-0.222 to -0.018) | +0.050 (+0.000 to +0.098) |

## Confirmation on training events, seeds 5 to 14

8,293 events, 66 high risk.

| Method | Caught | Missed | False alarms | Recall | Precision | F2 | PR-AUC |
|---|---|---|---|---|---|---|---|
| Rule | 47.0 | 19.0 | 261.0 | 0.712 ± 0.000 | 0.153 ± 0.000 | 0.411 ± 0.000 | 0.222 ± 0.012 |
| Quantum: before | 34.6 | 31.4 | 175.2 | 0.524 ± 0.095 | 0.168 ± 0.021 | 0.363 ± 0.038 | 0.266 ± 0.022 |
| Quantum: after | 43.5 | 22.5 | 229.8 | 0.659 ± 0.035 | 0.159 ± 0.008 | 0.405 ± 0.018 | 0.247 ± 0.016 |
| Neural network: before | 34.6 | 31.4 | 177.0 | 0.524 ± 0.070 | 0.167 ± 0.021 | 0.363 ± 0.026 | 0.244 ± 0.020 |
| Neural network: after | 44.2 | 21.8 | 222.0 | 0.670 ± 0.027 | 0.166 ± 0.005 | 0.417 ± 0.013 | 0.284 ± 0.013 |
| Logistic regression: before | 37.5 | 28.5 | 226.8 | 0.568 ± 0.058 | 0.145 ± 0.022 | 0.356 ± 0.027 | 0.224 ± 0.013 |
| Logistic regression: after | 44.5 | 21.5 | 233.6 | 0.674 ± 0.031 | 0.160 ± 0.006 | 0.410 ± 0.015 | 0.241 ± 0.008 |
| SVM: before | 37.8 | 28.2 | 224.1 | 0.573 ± 0.086 | 0.150 ± 0.025 | 0.359 ± 0.017 | 0.239 ± 0.010 |
| SVM: after | 46.1 | 19.9 | 245.9 | 0.698 ± 0.031 | 0.158 ± 0.008 | 0.415 ± 0.017 | 0.239 ± 0.013 |
| XGBoost, 8 features: before | 39.9 | 26.1 | 184.3 | 0.605 ± 0.072 | 0.180 ± 0.015 | 0.408 ± 0.026 | 0.248 ± 0.027 |
| XGBoost, 8 features: after | 42.4 | 23.6 | 181.5 | 0.642 ± 0.026 | 0.189 ± 0.005 | 0.434 ± 0.013 | 0.281 ± 0.022 |
| XGBoost, all features: before | 36.0 | 30.0 | 121.4 | 0.545 ± 0.091 | 0.235 ± 0.037 | 0.426 ± 0.046 | 0.359 ± 0.027 |
| XGBoost, all features: after | 44.0 | 22.0 | 169.8 | 0.667 ± 0.017 | 0.206 ± 0.009 | 0.461 ± 0.015 | 0.383 ± 0.019 |

## Every idea, one at a time (seeds 0 to 4)

| Model | Step | Recall | Precision | F2 | PR-AUC |
|---|---|---|---|---|---|
| Rule | alert at -6 | 0.712 ± 0.000 | 0.153 ± 0.000 | 0.411 ± 0.000 | 0.210 ± 0.006 |
| Rule | tuned threshold | 0.703 ± 0.040 | 0.152 ± 0.003 | 0.408 ± 0.014 | 0.210 ± 0.006 |
| Quantum | Before | 0.500 ± 0.062 | 0.167 ± 0.015 | 0.355 ± 0.011 | 0.266 ± 0.022 |
| Quantum | 0 pooled threshold | 0.615 ± 0.051 | 0.161 ± 0.012 | 0.393 ± 0.024 | 0.282 ± 0.026 |
| Quantum | 1 change from latest risk | 0.682 ± 0.036 | 0.151 ± 0.003 | 0.400 ± 0.011 | 0.207 ± 0.008 |
| Quantum | 2 trend features | 0.721 ± 0.064 | 0.150 ± 0.012 | 0.408 ± 0.013 | 0.256 ± 0.012 |
| Quantum | 3 misses cost 4x | 0.485 ± 0.070 | 0.178 ± 0.023 | 0.356 ± 0.022 | 0.273 ± 0.022 |
| Quantum | 3 smooth F2 loss | 0.173 ± 0.175 | 0.098 ± 0.096 | 0.146 ± 0.141 | 0.224 ± 0.039 |
| Quantum | 4 calibration, Platt | 0.627 ± 0.041 | 0.158 ± 0.009 | 0.394 ± 0.023 | 0.277 ± 0.023 |
| Quantum | 4 calibration, isotonic | 0.509 ± 0.035 | 0.185 ± 0.011 | 0.377 ± 0.023 | 0.255 ± 0.023 |
| Quantum | 5 rule plus model, stacked | 0.615 ± 0.025 | 0.156 ± 0.007 | 0.386 ± 0.010 | 0.239 ± 0.006 |
| Quantum | 5 rule or model alerts | 0.718 ± 0.008 | 0.150 ± 0.003 | 0.409 ± 0.006 | 0.282 ± 0.026 |
| Quantum | 5 rule and model agree | 0.661 ± 0.033 | 0.169 ± 0.007 | 0.417 ± 0.018 | 0.282 ± 0.026 |
| Quantum | 5 model starts from the rule | 0.691 ± 0.052 | 0.165 ± 0.008 | 0.421 ± 0.011 | 0.239 ± 0.010 |
| Neural network | Before | 0.503 ± 0.061 | 0.167 ± 0.012 | 0.356 ± 0.016 | 0.263 ± 0.037 |
| Neural network | 0 pooled threshold | 0.573 ± 0.070 | 0.157 ± 0.033 | 0.367 ± 0.019 | 0.277 ± 0.022 |
| Neural network | 1 change from latest risk | 0.630 ± 0.075 | 0.151 ± 0.011 | 0.384 ± 0.029 | 0.208 ± 0.008 |
| Neural network | 2 trend features | 0.642 ± 0.083 | 0.161 ± 0.013 | 0.399 ± 0.009 | 0.232 ± 0.009 |
| Neural network | 3 misses cost 4x | 0.567 ± 0.045 | 0.172 ± 0.028 | 0.385 ± 0.029 | 0.270 ± 0.020 |
| Neural network | 3 smooth F2 loss | 0.303 ± 0.117 | 0.244 ± 0.109 | 0.267 ± 0.082 | 0.253 ± 0.022 |
| Neural network | 4 calibration, Platt | 0.591 ± 0.054 | 0.169 ± 0.010 | 0.393 ± 0.023 | 0.275 ± 0.020 |
| Neural network | 4 calibration, isotonic | 0.488 ± 0.050 | 0.186 ± 0.010 | 0.367 ± 0.024 | 0.262 ± 0.024 |
| Neural network | 5 rule plus model, stacked | 0.661 ± 0.041 | 0.154 ± 0.005 | 0.399 ± 0.018 | 0.229 ± 0.010 |
| Neural network | 5 rule or model alerts | 0.712 ± 0.000 | 0.152 ± 0.001 | 0.410 ± 0.001 | 0.277 ± 0.022 |
| Neural network | 5 rule and model agree | 0.670 ± 0.022 | 0.167 ± 0.005 | 0.418 ± 0.006 | 0.277 ± 0.022 |
| Neural network | 5 model starts from the rule | 0.573 ± 0.039 | 0.167 ± 0.007 | 0.385 ± 0.016 | 0.244 ± 0.022 |
| Logistic regression | Before | 0.600 ± 0.082 | 0.138 ± 0.009 | 0.358 ± 0.021 | 0.216 ± 0.025 |
| Logistic regression | 0 pooled threshold | 0.609 ± 0.046 | 0.144 ± 0.009 | 0.369 ± 0.006 | 0.233 ± 0.009 |
| Logistic regression | 1 change from latest risk | 0.667 ± 0.064 | 0.150 ± 0.009 | 0.394 ± 0.029 | 0.215 ± 0.009 |
| Logistic regression | 2 trend features | 0.648 ± 0.066 | 0.158 ± 0.006 | 0.400 ± 0.024 | 0.240 ± 0.009 |
| Logistic regression | 3 misses cost 4x | 0.555 ± 0.057 | 0.149 ± 0.016 | 0.356 ± 0.013 | 0.230 ± 0.010 |
| Logistic regression | 4 calibration, Platt | 0.552 ± 0.031 | 0.153 ± 0.003 | 0.362 ± 0.013 | 0.228 ± 0.008 |
| Logistic regression | 4 calibration, isotonic | 0.564 ± 0.033 | 0.156 ± 0.012 | 0.369 ± 0.011 | 0.236 ± 0.019 |
| Logistic regression | 5 rule plus model, stacked | 0.700 ± 0.007 | 0.157 ± 0.005 | 0.414 ± 0.006 | 0.228 ± 0.007 |
| Logistic regression | 5 rule or model alerts | 0.712 ± 0.000 | 0.150 ± 0.003 | 0.408 ± 0.005 | 0.233 ± 0.009 |
| Logistic regression | 5 rule and model agree | 0.682 ± 0.015 | 0.161 ± 0.002 | 0.414 ± 0.006 | 0.233 ± 0.009 |
| Logistic regression | 5 model starts from the rule | 0.676 ± 0.041 | 0.152 ± 0.007 | 0.399 ± 0.018 | 0.228 ± 0.011 |
| SVM | Before | 0.573 ± 0.080 | 0.144 ± 0.008 | 0.357 ± 0.029 | 0.237 ± 0.018 |
| SVM | 0 pooled threshold | 0.633 ± 0.029 | 0.143 ± 0.010 | 0.376 ± 0.021 | 0.246 ± 0.011 |
| SVM | 1 change from latest risk | 0.718 ± 0.017 | 0.151 ± 0.002 | 0.411 ± 0.005 | 0.206 ± 0.005 |
| SVM | 2 trend features | 0.648 ± 0.033 | 0.161 ± 0.009 | 0.404 ± 0.020 | 0.236 ± 0.007 |
| SVM | 3 misses cost 4x | 0.552 ± 0.030 | 0.156 ± 0.016 | 0.365 ± 0.025 | 0.218 ± 0.017 |
| SVM | 4 calibration, Platt | 0.594 ± 0.039 | 0.151 ± 0.004 | 0.374 ± 0.018 | 0.241 ± 0.009 |
| SVM | 4 calibration, isotonic | 0.588 ± 0.017 | 0.156 ± 0.009 | 0.378 ± 0.015 | 0.237 ± 0.013 |
| SVM | 5 rule plus model, stacked | 0.667 ± 0.036 | 0.157 ± 0.008 | 0.404 ± 0.020 | 0.230 ± 0.008 |
| SVM | 5 rule or model alerts | 0.712 ± 0.000 | 0.150 ± 0.002 | 0.407 ± 0.004 | 0.246 ± 0.011 |
| SVM | 5 rule and model agree | 0.652 ± 0.037 | 0.162 ± 0.004 | 0.405 ± 0.011 | 0.246 ± 0.011 |
| SVM | 5 model starts from the rule | 0.694 ± 0.033 | 0.156 ± 0.002 | 0.411 ± 0.011 | 0.227 ± 0.008 |
| XGBoost, 8 features | Before | 0.612 ± 0.073 | 0.176 ± 0.006 | 0.408 ± 0.024 | 0.257 ± 0.013 |
| XGBoost, 8 features | 0 pooled threshold | 0.709 ± 0.066 | 0.157 ± 0.013 | 0.414 ± 0.017 | 0.292 ± 0.012 |
| XGBoost, 8 features | 1 change from latest risk | 0.658 ± 0.014 | 0.158 ± 0.008 | 0.402 ± 0.010 | 0.221 ± 0.003 |
| XGBoost, 8 features | 2 trend features | 0.652 ± 0.095 | 0.153 ± 0.014 | 0.390 ± 0.026 | 0.241 ± 0.011 |
| XGBoost, 8 features | 3 misses cost 4x | 0.697 ± 0.054 | 0.153 ± 0.013 | 0.405 ± 0.007 | 0.280 ± 0.015 |
| XGBoost, 8 features | 4 calibration, Platt | 0.642 ± 0.020 | 0.193 ± 0.009 | 0.438 ± 0.015 | 0.298 ± 0.002 |
| XGBoost, 8 features | 4 calibration, isotonic | 0.655 ± 0.052 | 0.184 ± 0.013 | 0.432 ± 0.017 | 0.257 ± 0.009 |
| XGBoost, 8 features | 5 rule plus model, stacked | 0.667 ± 0.039 | 0.159 ± 0.009 | 0.406 ± 0.022 | 0.241 ± 0.008 |
| XGBoost, 8 features | 5 rule or model alerts | 0.715 ± 0.007 | 0.151 ± 0.003 | 0.409 ± 0.006 | 0.292 ± 0.012 |
| XGBoost, 8 features | 5 rule and model agree | 0.661 ± 0.046 | 0.165 ± 0.011 | 0.412 ± 0.018 | 0.292 ± 0.012 |
| XGBoost, 8 features | 5 model starts from the rule | 0.636 ± 0.024 | 0.159 ± 0.009 | 0.397 ± 0.018 | 0.217 ± 0.009 |
| XGBoost, all features | Before | 0.573 ± 0.077 | 0.216 ± 0.036 | 0.424 ± 0.020 | 0.365 ± 0.018 |
| XGBoost, all features | 0 pooled threshold | 0.706 ± 0.035 | 0.195 ± 0.005 | 0.462 ± 0.010 | 0.386 ± 0.012 |
| XGBoost, all features | 1 change from latest risk | 0.648 ± 0.058 | 0.185 ± 0.004 | 0.431 ± 0.019 | 0.284 ± 0.014 |
| XGBoost, all features | 2 trend features | 0.679 ± 0.017 | 0.187 ± 0.015 | 0.444 ± 0.014 | 0.382 ± 0.014 |
| XGBoost, all features | 3 misses cost 4x | 0.706 ± 0.036 | 0.175 ± 0.015 | 0.438 ± 0.017 | 0.393 ± 0.020 |
| XGBoost, all features | 4 calibration, Platt | 0.694 ± 0.020 | 0.210 ± 0.005 | 0.475 ± 0.012 | 0.388 ± 0.011 |
| XGBoost, all features | 4 calibration, isotonic | 0.618 ± 0.057 | 0.206 ± 0.003 | 0.441 ± 0.025 | 0.366 ± 0.013 |
| XGBoost, all features | 5 rule plus model, stacked | 0.661 ± 0.023 | 0.190 ± 0.014 | 0.441 ± 0.018 | 0.353 ± 0.011 |
| XGBoost, all features | 5 rule or model alerts | 0.736 ± 0.020 | 0.153 ± 0.003 | 0.418 ± 0.010 | 0.386 ± 0.012 |
| XGBoost, all features | 5 rule and model agree | 0.676 ± 0.025 | 0.187 ± 0.009 | 0.443 ± 0.002 | 0.386 ± 0.012 |
| XGBoost, all features | 5 model starts from the rule | 0.567 ± 0.083 | 0.212 ± 0.029 | 0.418 ± 0.020 | 0.318 ± 0.010 |
| Quantum | helpful changes joined | 0.661 ± 0.060 | 0.153 ± 0.002 | 0.397 ± 0.020 | 0.202 ± 0.003 |
| Neural network | helpful changes joined | 0.667 ± 0.028 | 0.149 ± 0.003 | 0.393 ± 0.011 | 0.199 ± 0.007 |
| Logistic regression | helpful changes joined | 0.685 ± 0.031 | 0.156 ± 0.005 | 0.409 ± 0.015 | 0.218 ± 0.003 |
| SVM | helpful changes joined | 0.733 ± 0.014 | 0.149 ± 0.001 | 0.410 ± 0.005 | 0.204 ± 0.006 |
| XGBoost, 8 features | helpful changes joined | 0.642 ± 0.020 | 0.193 ± 0.009 | 0.438 ± 0.015 | 0.298 ± 0.002 |
| XGBoost, all features | helpful changes joined | 0.694 ± 0.020 | 0.210 ± 0.005 | 0.475 ± 0.012 | 0.388 ± 0.011 |

"0 pooled threshold" averages four inner models and sets the threshold on all their out-of-fold scores. The smooth F2 loss needs a gradient-trained network, so it was tried only on the quantum model and the neural network.
