# Prior work, each source opened and read on 2026-12-30 (abstract at least)

## Designs that already exist
| Module | Closest published work | What it means here |
|---|---|---|
| V1 residual on a known baseline | [Physics-anchored residual QNNs, Wang et al. 2026](https://arxiv.org/abs/2610.26279); [multi-stage residual learning, Daskin 2026](https://arxiv.org/abs/2603.10083); [readout bypass hybrids, Zhang et al. 2025](https://arxiv.org/abs/2511.20922) | Not new |
| V2 quantum memory over a sequence | [VQ recurrent network, Takaki et al. 2020](https://arxiv.org/abs/2012.11242); [Viqueira et al. 2023](https://arxiv.org/abs/2310.20671); [hybrid quantum RNN, Xu 2025](https://arxiv.org/abs/2510.25557) | Not new |
| V2 waiting time as learned free evolution | Closest found: [CTRQNets and LQNets, Mayorga and Yuan 2024](https://arxiv.org/pdf/2408.15462), continuous time but a fixed step, and classical [time-aware LSTM, Baytas et al. 2017](https://par.nsf.gov/servlets/purl/10026428) | Found nothing the same in three searches. That is weak evidence, and the module did not help |
| V3 re-uploading | [Pérez-Salinas et al. 2019](https://arxiv.org/abs/1907.02085) | Not new |
| V4 uncertainty | [Learned variance, Kendall and Gal 2017](https://papers.nips.cc/paper/2017/hash/2650d6089a6d640c5e85b2b88265dc2b-Abstract.html); [uncertainty methods for quantum models, Wendlinger et al.](https://arxiv.org/pdf/2507.14919) | Not new |
| Mixture of circuits | [QMoE, Nguyen et al. 2025](https://arxiv.org/abs/2507.05190) | Not new |
| Quantum features in XGBoost | [Credit default, Ferenczi et al. 2025](https://arxiv.org/abs/2510.01129) | Not new |
| Quantum kernels | [Exponential concentration, Thanasilp et al. 2022](https://arxiv.org/abs/2208.11060) | Known scaling limit |
| Tensor network | [Stoudenmire and Schwab 2016](https://arxiv.org/abs/1605.05775) | Classical method |

Trainability: [McClean et al. 2018](https://www.arxiv.org/abs/1803.11173), [Cerezo et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7979934/), [noise-induced plateaus, Wang et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8630047). Benchmarks where classical models match or beat quantum ones: [Bowles et al. 2024](https://arxiv.org/abs/2403.07059), [Fellner et al. 2026](https://iopscience.iop.org/article/10.1088/2632-2153/ae365f).

One search for quantum models on conjunction warnings found only classical work. A [quantum regressor for satellite trajectories](https://doi.org/10.1145/3849728.3849842) exists, but its page could not be opened, so its content is unchecked.

## Published results on the ESA data
| Source | Result | Comparable? |
|---|---|---|
| [ESA challenge paper, Uriot et al.](https://arxiv.org/pdf/2008.03069v2.pdf), winner "sesc" | Score 0.556, F2 0.733 | Yes: official test set (2,167 events, 150 high risk) and same metrics. Our rule reproduces the paper's baseline exactly (0.694, F2 0.739) |
| Same paper, second place "dietmarw" | Score 0.571, F2 0.765 (highest F2 in the top 10) | Yes, as above |
| Same paper, cross-validated LightGBM | F2 0.607 against 0.600 for the rule | Not comparable: random splits of training and test events together, about 2% high risk |
| [Kelvins leaderboard](https://kelvins.esa.int/collision-avoidance-challenge/leaderboard/) | Best 0.547 (Vidente) | Not comparable: differs from the paper's final ranking and the page does not say which events it scores |
| [JDevender007, code repository](https://github.com/JDevender007/space-project) | 0.694, F2 0.739, equal to the rule | Same test set, not peer reviewed |
| [Rana 2026, preprint](https://zenodo.org/records/25440324) | Average precision 0.700 for boosting, 0.677 for the rule, interval includes zero | Not comparable: 129 positives, different holdout |
| [Zerrouki et al. 2025](https://www.researchgate.net/publication/399040053_Improving_Satellite_Collision_Risk_Prediction_via_Physics-Informed_Generative_Adversarial_Networks) | F2 0.824 for the rule, 0.789 LightGBM | Not comparable: own 80/20 split |
| [Kalyanaraman et al. 2026](https://www.epj-conferences.org/articles/epjconf/pdf/2026/10/epjconf_gcmm2025_02006.pdf) | F2 0.61 | Not comparable: own 70/30 split |
| [Monte Carlo ensembles, 2026](https://link.springer.com/article/10.1007/s10489-026-07494-6) | Not read, the page failed to open | Unknown |
