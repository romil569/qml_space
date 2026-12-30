# Quantum architecture study: verdict RED, frozen

Research only. Nothing here is used by the app, and no file outside `research/` changed on this branch.

- `PROTOCOL.md`: question, hypotheses and keep rule, written before any run
- `SUCCESS_RULE.md`: the GREEN, YELLOW, RED rule, and what had already run when it was written
- `PRIOR_WORK.md`: published designs and results, with links
- `results/`: `tuning.jsonl` (every tuning run), `ablation.json` (V0 to V4, twins, baselines), `verdict.json` (rule applied, plus the not-clean ESA test), `other_designs.json`, `analysis.json` (trainability, CNOT ablation, sizes, noise), `final_table.md`, three charts, `SHA256SUMS`

## The modules
Logit of V1: `m = a·b + c + 4⟨Z0⟩`, with `b = max(latest risk, -10) + 6` and `a, c` starting at 1 and 0.
- V0 circuit: one RY upload per qubit, angle `(π/2)·tanh(x/2)`, then 3 layers of RZ·RY·RZ turns and a ring of 8 CNOTs.
- V2 adds `Σ g_i⟨Z_i⟩` from 4 memory qubits. Per warning: RZ(ω_i·Δt), RY(s_i·angle + d_i), a trainable turn, a CNOT ring. `g` starts at 0.
- V3 uploads 8 (or 16) more features before layers 2 and 3, each angle with a learned scale (starting at 0) and shift.
- V4 predicts a logit variance `v = softplus(u⟨Z4⟩ + d)` and trains on `m / sqrt(1 + πv/8)`.

## Reproduce
Put the ESA files in `data/esa/` as the main README says, install `requirements.txt`, then from the repository root:
```
python -m research.study      # tuning, 10-seed tests, keep rule (about 30 minutes on 4 cores)
python -m research.verdict    # success rule and the not-clean ESA test
python -m research.compare    # other designs, 3 seeds
python -m research.analysis   # trainability, CNOTs, sizes, noise (about 35 minutes)
python -m research.charts     # final table and charts
```
Finished runs are cached per setting and seed in `research/cache/`, so a stopped run continues where it left off.

## Not run
Ideas A to D (correction on XGBoost, circuit ensemble, pre-training, distillation) were proposed after the verdict and dropped when RED was accepted.
