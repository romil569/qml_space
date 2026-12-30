# QML Space: Phase 2 before and after

Dec 29, 2026 · romil

The new quantum model ranks risky events far better than the original circuit: test PR-AUC rose from 0.29 to 0.64. It does not beat the classical models or the simple rule “the latest risk stays the same”. Its yes/no alerts are worse than that rule’s, and there is no quantum advantage here.

## Test results

The test set has 2,167 events, 150 of them high risk. It was opened once, after every model was frozen. Values are mean ± standard deviation over 5 seeds. A lower challenge score is better.

| Model | PR-AUC | Recall | Precision | F1 | F2 | Challenge score | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Rule: latest risk stays the same | 0.665 | 0.767 | 0.646 | 0.701 | 0.739 | 0.694 | 95.5% |
| **Before:** original circuit | 0.293 ± 0.011 | 0.576 ± 0.143 | 0.367 ± 0.005 | 0.442 ± 0.049 | 0.511 ± 0.096 | 1.597 ± 0.779 | 90.2% ± 0.8 |
| **After:** best quantum model | 0.640 ± 0.060 | 0.469 ± 0.146 | 0.715 ± 0.090 | 0.547 ± 0.103 | 0.496 ± 0.133 | 1.666 ± 0.828 | 94.9% ± 0.4 |
| Best classical, same 8 features (MLP) | 0.639 ± 0.022 | 0.579 ± 0.138 | 0.630 ± 0.066 | 0.590 ± 0.066 | 0.581 ± 0.110 | 1.383 ± 0.653 | 94.6% ± 0.6 |
| Best classical, all features (XGBoost) | 0.642 ± 0.012 | 0.516 ± 0.104 | 0.707 ± 0.031 | 0.590 ± 0.063 | 0.542 ± 0.090 | 1.823 ± 0.692 | 95.1% ± 0.3 |

Always answering “low risk” would score 93.1% accuracy and catch nothing.

### What this shows

- **Better:** ranking (PR-AUC), precision, F1 and accuracy all rose from before to after.
- **Not better:** average recall fell from 0.58 to 0.47. F2 and the challenge score did not improve.
- **Quantum against classical:** a tie on PR-AUC with the same features. The difference is 0.000, with a 95% interval from -0.015 to 0.020. The MLP had the higher average recall and F2.
- **Quantum against the rule:** the rule’s PR-AUC is slightly higher, but the gap is within noise (95% interval -0.077 to 0.021). The rule’s recall, F2 and challenge score are clearly better.

No trained model here, quantum or classical, beat the rule overall. The rule’s 0.694 matches the score published in the [challenge paper](https://arxiv.org/pdf/2008.03069), which supports the data handling and scoring code.

## Cross-validation and what helped

These scores come from the 8,293 training events, of which only 66 (0.8%) are high risk. They were used to choose the models.

| Model | Settings tried | PR-AUC | F2 | Challenge score |
| --- | --- | --- | --- | --- |
| Rule: latest risk stays the same | none | 0.210 ± 0.006 | 0.411 | 0.80 |
| Before: original circuit | 1 | 0.074 ± 0.002 | 0.235 ± 0.016 | 2.39 ± 0.67 |
| After: best quantum model | 36 | 0.274 ± 0.026 | 0.357 ± 0.052 | 1.26 ± 0.28 |
| SVM, same 8 features | 36 | 0.242 ± 0.019 | 0.360 ± 0.027 | 1.25 ± 0.12 |
| XGBoost, same 8 features | 36 | 0.251 ± 0.021 | 0.403 ± 0.032 | 1.02 ± 0.17 |
| MLP, same 8 features | 36 | 0.283 ± 0.010 | 0.353 ± 0.025 | 1.22 ± 0.11 |
| SVM, all features | 36 | 0.255 ± 0.018 | 0.327 ± 0.025 | 2.27 ± 0.28 |
| XGBoost, all features | 36 | 0.359 ± 0.028 | 0.445 ± 0.013 | 1.19 ± 0.19 |
| MLP, all features | 36 | 0.227 ± 0.025 | 0.314 ± 0.035 | 2.17 ± 0.51 |

The quantum model’s 36 includes the two runs of the original circuit.

**The final quantum model** encodes 8 features as angles on 8 qubits. It uses 3 layers of rotations with a ring of entangling gates, balanced batches and the Adam optimizer.

- **Biggest gain:** angle encoding with a new circuit and training setup, 0.074 to 0.226.
- **Smaller gains:** 8 features instead of 4 (0.251), then 3 layers instead of 2 (0.274). Both are close to the noise level.
- **No gain:** data re-uploading, amplitude encoding, PCA, classical layers around the circuit, quantum kernels, SPSA and natural gradient.
- **Barren plateaus:** the gradient variance falls about 24 times from 4 to 8 qubits at 3 layers. Training still works at 8 qubits, but adding many more would be harder.

Over 300 training steps, train loss fell from 0.40 to 0.26 and validation loss from 0.43 to 0.33. Neither turned upward, so there is a gap but no clear sign of worsening overfitting.

## Method and limits

- **Task:** predict whether an event’s final risk is at least 1 in a million (log10 risk of -6 or higher), using only warnings issued at least 2 days before closest approach.
- **Splits:** 5-fold cross-validation by event with 5 seeds. Imputation, scaling, feature selection and balancing were fitted on training folds only. Thresholds and early stopping used a separate validation fold.
- **Selection:** each model was chosen by mean cross-validated PR-AUC. A quantum change was kept only if that average rose.
- **“Before” model:** the original circuit takes two inputs, so it received the two best features. It kept its original training rule, for 5 epochs.

### Limits

- **Few risky examples.** With 66 in training, each validation fold holds about 13, so alert thresholds are unstable. This is why recall varies so much between seeds.
- **The test set is different by design.** ESA put 6.9% high-risk events in the test set against 0.8% in training. Test and cross-validation scores are not directly comparable.
- **Small differences are not meaningful.** Many quantum variants fall within one standard deviation of the winner.
- **Simulation only.** Circuits were simulated exactly, without hardware noise.
- **The test set is now used.** Any further tuning needs new data for a clean final score.

Data: European Space Agency, [Collision Avoidance Challenge dataset](https://zenodo.org/records/4463683), licensed under CC BY 4.0. The events were filtered and turned into features for this project.

## Quantum experiment log

Cross-validated on training events, mean ± standard deviation over 5 seeds. Each group changes the best model found so far. The full log, including all 216 classical runs and every metric, is in [`results/RESULTS.md`](../../results/RESULTS.md).

| Group | Change | PR-AUC | F2 | Kept |
| --- | --- | --- | --- | --- |
| Before | Original circuit, first 2 data columns | 0.015 ± 0.001 | 0.078 ± 0.005 | no |
| Before | Original circuit, 2 best features | 0.074 ± 0.002 | 0.235 ± 0.016 | baseline |
| Start | Angle encoding, 4 qubits, 2 layers | 0.226 ± 0.018 | 0.360 ± 0.021 | yes |
| Data | 6 features and qubits | 0.217 ± 0.043 | 0.326 ± 0.034 | no |
| Data | 8 features and qubits | 0.251 ± 0.033 | 0.372 ± 0.038 | yes |
| Data | PCA instead of feature selection | 0.141 ± 0.027 | 0.221 ± 0.020 | no |
| Encoding | Data re-uploading | 0.237 ± 0.043 | 0.354 ± 0.025 | no |
| Encoding | Amplitude encoding, 15 features | 0.093 ± 0.020 | 0.206 ± 0.031 | no |
| Encoding | Angle range π/4 | 0.236 ± 0.020 | 0.369 ± 0.029 | no |
| Encoding | Angle range π | 0.210 ± 0.041 | 0.346 ± 0.041 | no |
| Circuit | 1 layer | 0.118 ± 0.064 | 0.260 ± 0.091 | no |
| Circuit | 3 layers | 0.274 ± 0.026 | 0.357 ± 0.052 | yes |
| Circuit | 5 layers | 0.265 ± 0.020 | 0.368 ± 0.028 | no |
| Circuit | No entanglement | 0.210 ± 0.006 | 0.388 ± 0.013 | no |
| Circuit | Linear entanglement | 0.235 ± 0.009 | 0.364 ± 0.019 | no |
| Circuit | Full entanglement | 0.258 ± 0.029 | 0.374 ± 0.017 | no |
| Hybrid | Trainable input scale | 0.236 ± 0.028 | 0.342 ± 0.051 | no |
| Hybrid | Linear layer before | 0.249 ± 0.029 | 0.345 ± 0.013 | no |
| Hybrid | Linear layer after | 0.244 ± 0.029 | 0.368 ± 0.043 | no |
| Hybrid | Linear layers before and after | 0.261 ± 0.031 | 0.353 ± 0.034 | no |
| Training | SMOTE instead of balanced batches | 0.250 ± 0.019 | 0.358 ± 0.032 | no |
| Training | Class weights | 0.261 ± 0.034 | 0.340 ± 0.023 | no |
| Training | Learning rate 0.01 | 0.236 ± 0.017 | 0.342 ± 0.039 | no |
| Training | Learning rate 0.02 | 0.256 ± 0.023 | 0.339 ± 0.054 | no |
| Training | Learning rate 0.1 | 0.260 ± 0.028 | 0.361 ± 0.030 | no |
| Training | Batch 64 | 0.250 ± 0.029 | 0.334 ± 0.039 | no |
| Training | Batch 256 | 0.257 ± 0.033 | 0.372 ± 0.042 | no |
| Training | Small-angle start | 0.244 ± 0.016 | 0.353 ± 0.028 | no |
| Training | No early stopping | 0.270 ± 0.030 | 0.360 ± 0.044 | no |
| Training | 600 steps, more patience | 0.270 ± 0.026 | 0.357 ± 0.036 | no |
| Optimizer | SPSA | 0.211 ± 0.032 | 0.335 ± 0.055 | no |
| Optimizer | Natural gradient (QNG) | 0.260 ± 0.012 | 0.362 ± 0.037 | no |
| Kernel | 1 layer, bandwidth 0.5, C 1 | 0.166 ± 0.016 | 0.332 ± 0.025 | no |
| Kernel | 2 layers, bandwidth 0.5, C 1 | 0.155 ± 0.013 | 0.335 ± 0.020 | no |
| Kernel | 2 layers, bandwidth 0.25, C 1 | 0.191 ± 0.015 | 0.328 ± 0.041 | no |
| Kernel | 2 layers, bandwidth 0.25, C 0.1 | 0.237 ± 0.018 | 0.368 ± 0.028 | no |
