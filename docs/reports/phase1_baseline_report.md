# QML Space: Phase 1 baseline report

Dec 29, 2026 · romil

The 74.5% result reproduces exactly, but the model has learned nothing: the “collision risk” labels it trains on are random GPS noise. The labels need replacing before any circuit tuning can help.

## Baseline

The project is a binary classifier: for each point on one satellite’s orbit, it predicts “safe” or “collision risk” from the x and y position. The circuit is a 4-qubit variational classifier with SMOTE oversampling. The only interface is the command line plus saved plots.

Quick mode on `sample_satellite_data.csv` (format `mixed`, 5 epochs) gives the same result as the November 2025 log. It took about 90 seconds to train.

| Metric | Quantum model | Always answering “safe” |
| --- | --- | --- |
| Accuracy | 74.5% | 96.0% |
| Precision (risk) | 10.9% (6 of 55 alerts) | none raised |
| Recall (risk) | 75.0% (6 of 8) | 0% |
| F1 (risk) | 0.19 | 0 |

Confusion matrix on 200 test points: 143 safe points correct, 49 false alarms, 6 risks caught, 2 missed.

That result depends on one draw of the noise. With the CSV format set to `auto` instead of `mixed`, the same command scores 34.0%.

### Repeated over 10 seeds

Each seed redraws the noise and the split, tunes the threshold on validation data, and scores a separate test set. Values are mean ± standard deviation. A ROC AUC of 0.50 is a coin flip.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| Quantum, 5 epochs | 0.49 ± 0.25 | 0.04 ± 0.02 | 0.53 ± 0.36 | 0.07 ± 0.04 | 0.51 ± 0.11 |
| Quantum, 30 epochs | 0.54 ± 0.28 | 0.03 ± 0.02 | 0.45 ± 0.39 | 0.06 ± 0.04 | 0.51 ± 0.10 |
| SVM | 0.48 ± 0.21 | 0.04 ± 0.02 | 0.47 ± 0.32 | 0.07 ± 0.04 | 0.47 ± 0.14 |
| Random forest | 0.60 ± 0.20 | 0.04 ± 0.02 | 0.37 ± 0.29 | 0.07 ± 0.03 | 0.50 ± 0.15 |
| Logistic regression | 0.48 ± 0.23 | 0.04 ± 0.02 | 0.50 ± 0.31 | 0.07 ± 0.03 | 0.50 ± 0.13 |
| MLP | 0.38 ± 0.20 | 0.04 ± 0.01 | 0.65 ± 0.28 | 0.08 ± 0.02 | 0.48 ± 0.15 |

### Training and validation curves

Training improves slightly while validation stays at chance, so the model is fitting noise. Validation loss is class-balanced to match the oversampled training data.

| Epoch | Train loss | Validation loss | Train AUC | Validation AUC |
| --- | --- | --- | --- | --- |
| 1 | 0.244 | 0.255 | 0.57 | 0.51 |
| 5 | 0.239 | 0.260 | 0.61 | 0.49 |
| 10 | 0.238 | 0.265 | 0.61 | 0.51 |
| 20 | 0.236 | 0.267 | 0.62 | 0.51 |
| 30 | 0.235 | 0.270 | 0.63 | 0.50 |

The 10-seed runs used a faster simulator of the same circuit, checked against the project’s own output and gradients. The runs used PennyLane 0.42.3, in a scratch copy of the project.

## Why tuning cannot help yet

Every “risk” label in the CSV runs comes from random noise, not from satellites coming close to each other.

- **What the code does.** `physics.py` builds a circular orbit, adds about 10 m of random GPS noise, then marks a point as risky if its radius is more than two standard deviations from the average. That flags roughly 4 to 5% of points at random.
- **No real close approaches.** The nearest any two satellites get is about 50 km, and the collision threshold is 1 km.
- **The CSV is barely used.** Only 4 of its 10 rows are loaded, and the `collision_risk` column does not reach the final labels.
- **The default mode has no risks at all.** In 6 synthetic seeds I tried, and in the logged synthetic runs, there were 0 risky points. Training loss falls to zero because every answer is “safe”.

A random forest given the orbit radius scores 99.7% accuracy and F1 of 0.97 over the same 10 seeds. That only recovers the labelling rule. It would look like a large improvement, but it would be label leakage and says nothing about collisions.

## Problems found

The first four affect whether any reported number can be trusted.

| Problem | Where | Effect |
| --- | --- | --- |
| Labels are noise | `physics.py`, `_detect_collisions` | Nothing to learn |
| Threshold is tuned on the test set | `quantum_model.py`, `evaluate` | Scores look better than they are |
| Scaler is fitted before the split | `main.py`, `prepare_data` | Minor test-data leakage |
| Quantum models are scored on training data in the full run | `main.py`, `train_quantum_models` | Inflated quantum accuracy |
| 4% risk class, with only 8 risky test points | Dataset | One point moves recall by 12.5 points |
| Quantum SVM crashes: `Projector` is missing `wires` | `quantum_model.py`, `quantum_kernel` | The full pipeline cannot finish |
| Quantum SVM kernel is wrong even after that fix: it is asymmetric and its diagonal is not 1 | `quantum_model.py`, `quantum_kernel` | Not a valid kernel |
| `print_summary` uses `final_viz_path`, which is not defined there | `main.py`, line 588 | Would crash the full pipeline at its last step |
| Two of the four qubits receive no input, and amplitude encoding discards the size of the input | `quantum_model.py`, `hybrid_feature_map` | Wasted circuit capacity |
| Hyperparameter search optimizes plain accuracy | `hyperopt.py` | Rewards always answering “safe” |
| PennyLane version is not capped | `requirements.txt` | A fresh install gets 0.45.1, and training crashes |
| Performance panel shows “TBD”, and several summary lines print a literal `.4f` | `visualization.py`, `main.py` | Results never shown |
| Leftover merge conflict markers | `README.md` | Cosmetic |

The log contains no completed full pipeline run, only quick runs. I did not test the live satellite (TLE) mode.

## Ranked improvement plan

Ordered by expected effect. Steps 1 to 3 come before any circuit work.

1. **Replace the data and labels.** I recommend the European Space Agency’s [Collision Avoidance Challenge dataset](https://zenodo.org/records/4463683). It holds real conjunction warnings from 2015 to 2019 with 103 features each, under a CC BY 4.0 license. The task becomes predicting whether a close approach ends up high risk, using only earlier warnings.
2. **Fix the evaluation.** Split by event, fit scaling and balancing on training folds only, and tune thresholds on validation data. Use cross-validation with at least 5 seeds and open the test set once.
3. **Fix the bugs above** and pin package versions, so the full pipeline finishes.
4. **Set strong classical baselines.** SVM, XGBoost and a small MLP, plus the simple rule “the latest risk estimate stays the same”.
5. **Improve the quantum model, one change at a time.** Start with angle encoding and data re-uploading on 4 to 8 selected features. Then test depth, entanglement, a corrected quantum kernel, and small classical layers around the circuit.
6. **Tune training.** Compare Adam, SPSA and QNG, learning rate, initialization and early stopping, and check for barren plateaus.

### What to expect

- High-risk events are rare: 515 of 15,321 in the [challenge paper](https://arxiv.org/pdf/2008.03069), at a risk of at least 1 in a million. Precision, recall, F1 and precision-recall AUC should lead, with accuracy reported beside them.
- The “latest risk” rule is hard to beat. It scored 0.694 in that paper against 0.556 for the winning team, where lower is better.
- A small quantum model may well lose to XGBoost here. The report will say so if it does.
- New results will not be directly comparable with 74.5%, because the task changes. The before and after report will score the original circuit on the new data as the fair “before”.

### Alternatives for step 1

- **Simulated close approaches from public satellite orbits.** This keeps the 3D orbit story, but risks would be computed by our own rule rather than observed.
- **Keep the current data.** Scores would stay at chance, or rise only through label leakage.
