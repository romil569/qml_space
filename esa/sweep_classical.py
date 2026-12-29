"""Random search for the classical models, with the same number of configurations as the quantum sweep.

usage: python -m esa.sweep_classical BUDGET K SELECT   (K and SELECT come from the best quantum model)
"""
import sys
import numpy as np
from .experiment import arrays, cached as evaluate, log


def draw(kind, rng):
    if kind == "svm":
        return dict(C=float(10 ** rng.uniform(-3, 2)), gamma=float(10 ** rng.uniform(-4, 0)),
                    kernel=str(rng.choice(["rbf", "rbf", "linear"])))
    if kind == "xgb":
        return dict(max_depth=int(rng.integers(1, 7)), learning_rate=float(10 ** rng.uniform(-2.3, -.7)),
                    subsample=float(rng.uniform(.5, 1)), colsample_bytree=float(rng.uniform(.3, 1)),
                    min_child_weight=float(10 ** rng.uniform(-1, 1.3)), reg_lambda=float(10 ** rng.uniform(-1, 1.5)),
                    scale_pos_weight=float(10 ** rng.uniform(0, 2)))
    return dict(hidden=[(8,), (16,), (32,), (16, 16)][rng.integers(4)], alpha=float(10 ** rng.uniform(-4, 1)),
                lr=float(10 ** rng.uniform(-3.5, -2)), pos_ratio=float(rng.uniform(.05, 1)))


def main():
    budget, k, select = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    data = arrays()
    cfg = dict(model="rule"); log("rule", "latest risk stays the same", cfg, evaluate(cfg, data))
    for scope, kk in (("same", k), ("all", None)):
        for kind in ("svm", "xgb", "mlp"):
            rng = np.random.default_rng(0)
            for i in range(budget):
                cfg = dict(model=kind, k=kk, select=select, **draw(kind, rng))
                log(f"{kind}-{scope}", f"{kind} search {i + 1}", cfg, evaluate(cfg, data))


if __name__ == "__main__":
    main()
