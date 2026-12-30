# Protocol, fixed before any run

**Research question.** On real conjunction warnings, does extending a small variational circuit with problem-specific modules improve high-risk alerts over the "latest risk" rule, tuned XGBoost and classical models of similar size?

**Hypothesis.** Most of the signal is in the latest risk, so a circuit that only learns a correction should beat one that learns the risk from scratch (H1). The order and spacing of warnings (H2) and more input features (H3) carry extra signal the correction can use. If a gain is due to the quantum part, it must survive swapping that part for a classical one of similar size (H4).

**Versions.** Each module starts switched off, so a version begins training as the version it extends.
- V0: the existing 8-qubit, 3-layer circuit, no change. Its alert threshold is pooled over the inner folds.
- V1: V0 + residual learning. The circuit corrects the rule's risk. *This is the model the app already uses.*
- V2: + temporal module, reading the last warnings in order, with the time between them.
- V3: + learned encoding with data re-uploading, using more features.
- V4: + uncertainty output.

**Data and folds.** The 8,293 ESA training events (66 high risk) and the nested cross-validation of `esa/improve.py`. The old test set and the 599 once-unused events have both been opened, so they are not read. There is no clean final test left.

**Tuning.** Each new version, and each classical twin, gets the same budget: 4 settings on seeds 20 to 22, best mean F2 taken forward. Nothing is chosen on seeds 30 to 39.

**Test.** Seeds 30 to 39 for everything, the same folds for every method. Main score F2. Intervals: 95%, 4,000 resamples of events, paired between methods.

**Keep a module only if** the whole interval for its F2 gain over the last kept version is above zero. If not, it is recorded and dropped, and the next module builds on the last kept version. For V4, which is not meant to change alerts, keep it if F2 is not lower beyond noise and its uncertainty finds wrong decisions better than the plain distance from the alert threshold (paired interval of the AUROC difference above zero).

**Verdict against each baseline:** wins if the whole F2 interval is above zero, loses if below, otherwise ties.

**Known limits, stated in advance.** All seeds reuse the same 66 risky events, and seeds 30 to 39 were already used once to compare V0, V1 and the baselines. Baselines keep their round-2 settings: XGBoost had 36 tuning trials, more than any circuit here gets.

**App.** No file outside `research/` changes on this branch.

## Fixed details, also written before any run

- V1 against V0 on these folds is already known from the failure loop: F2 gain 0.026, interval 0.0003 to 0.0517. It passes the keep rule, only just.
- A classical twin swaps every quantum part for a classical one with about the same number of trainable values, never fewer than 95%: the circuit by a one-hidden-layer network, the memory register by a GRU, the re-uploads by a wider network input, the second readout by a second output.
- Tuning grids, 4 settings each. V2: 5 or 10 warnings, module learning rate .02 or .05. V3: 24 or 40 features, module learning rate .02 or .05. V4: starting variance small or medium, module learning rate .02 or .05. Twins: the same structural choice, learning rate .005 or .02. V0 and V1 twins: learning rate .005 or .02, weight decay 0 or .001.
- If a module is dropped, the full stack V1+V2+V3+V4 is still reported as a secondary result, so a module that only works together with a later one is not hidden.
- The other designs (projected quantum kernel, mixture of small circuits, quantum features in XGBoost, tensor network) are comparisons on seeds 20 to 22 only. They cannot replace the main line.
