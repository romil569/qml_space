# Search shortlist (each link opened 2026-12-30)

| Idea | Source | Why it could suit our data | Cost | What the source really shows |
|---|---|---|---|---|
| **Post-variational circuits** (chosen, B4) | [Huang and Rebentrost](https://arxiv.org/pdf/2307.10560) | Circuits stay fixed, only a linear readout is trained, so every event is used and gradients can't vanish | Low | Beat its variational baseline, lost to a small classical network on the binary test |
| **Reservoir / extreme learning** (chosen, merged into B4) | [Review](https://arxiv.org/pdf/2607.18552), [benchmark](https://arxiv.org/html/2606.15230) | Same trick, can cover all 113 features | Low | Review: no broad advantage over well matched classical reservoirs |
| **QBoost** (chosen, B5) | [Certo et al.](https://arxiv.org/pdf/2210.07984), [CVQBoost](https://arxiv.org/pdf/2503.11273) | Picks a small team of weak models, which limits overfitting with 66 risky events | Medium | Small gains over AdaBoost; XGBoost better at 1 to 2% positives, the closest to our 0.8% |
| QUBO feature selection | [Sahoo and Griffin](https://arxiv.org/pdf/2610.03161) | 113 overlapping features | Medium | At best about equal to using all features (0.885 against 0.871 on one set, lower on the other) |
| One-class anomaly detection | [Im et al.](https://arxiv.org/pdf/2603.02700) | Few risky examples needed | Medium | Beats one classical one-class model. Ignores risky labels, which we have |
| Born machine for extra risky samples | [Nuatho et al.](https://arxiv.org/html/2607.09113v1) | Few risky events | High | Behind the best classical oversampler, no significance test. We now have 163 more real risky events instead |
| Symmetry-aware circuits | [Nguyen et al.](https://arxiv.org/abs/2210.08566) | Fewer weights | Medium | Works when the data has a clear symmetry. Our mixed table has none that we can name |
