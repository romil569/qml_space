"""Scores for rare high-risk events, including the ESA challenge score."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             fbeta_score, precision_score, recall_score)
from .data import HIGH_RISK

LOW_VALUE = HIGH_RISK - 0.001  # the challenge clips every low-risk prediction to this


def challenge_score(true_risk, pred_risk):
    """MSE over truly high-risk events divided by F2. Lower is better."""
    true_risk = np.asarray(true_risk, float)
    pred = np.maximum(np.asarray(pred_risk, float), LOW_VALUE)
    high = true_risk >= HIGH_RISK
    f2 = fbeta_score(high, pred >= HIGH_RISK, beta=2, zero_division=0)
    return np.inf if f2 == 0 else float(np.mean((true_risk[high] - pred[high]) ** 2) / f2)


def to_risk(flag, latest_risk, floor):
    """Turn a yes/no alert into a risk value: at least `floor` if alerted, low otherwise."""
    return np.where(flag, np.maximum(latest_risk, floor), LOW_VALUE)


def best_threshold(y, p, beta=2):
    """Threshold with the best F-beta. Call on validation data only."""
    y, p = np.asarray(y).astype(bool), np.asarray(p)
    order = np.argsort(-p, kind="stable")
    ps, tp = p[order], np.cumsum(y[order])
    f = (1 + beta**2) * tp / (np.arange(1, len(p) + 1) + beta**2 * y.sum())
    f[:-1][ps[:-1] == ps[1:]] = -1  # cannot cut between equal scores
    return float(ps[np.argmax(f)])


def best_floor(true_risk, flag, latest_risk):
    """Alert risk value with the best challenge score. Call on validation data only."""
    grid = np.linspace(HIGH_RISK, -4, 21)
    return float(min(grid, key=lambda c: challenge_score(true_risk, to_risk(flag, latest_risk, c))))


def score(true_risk, p, threshold, latest_risk, floor):
    y = np.asarray(true_risk) >= HIGH_RISK
    flag = np.asarray(p) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[False, True]).ravel()
    return dict(pr_auc=average_precision_score(y, p), recall=recall_score(y, flag, zero_division=0),
                precision=precision_score(y, flag, zero_division=0),
                f1=fbeta_score(y, flag, beta=1, zero_division=0),
                f2=fbeta_score(y, flag, beta=2, zero_division=0),
                challenge=challenge_score(true_risk, to_risk(flag, latest_risk, floor)),
                accuracy=accuracy_score(y, flag), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
