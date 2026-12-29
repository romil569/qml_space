import numpy as np
import pandas as pd
import torch
from esa.circuit import reuploading_circuit
from esa.confirm import f2
from esa.improve import Quantum, soft_threshold, trend_features


def test_fast_circuit_matches_the_simulator():
    net, x = Quantum({}, 8), torch.randn(6, 8).double()
    old = 4 * reuploading_circuit(np.pi / 2 * torch.tanh(x / 2), net.w, 8, 3, "ring", False)[:, 0]
    assert torch.allclose(net(x), old)


def test_f2_and_soft_threshold():
    assert np.isclose(f2(2, 1, 4), 5 * 2 / (3 + 16))
    p = np.r_[np.full(5, .9), np.full(500, .001)]
    assert soft_threshold(p) == .9


def test_trend_features_ignore_late_warnings():
    cols = ["miss_distance", "c_sigma_t", "c_sigma_r", "t_sigma_t", "mahalanobis_distance", "c_position_covariance_det", "max_risk_estimate"]
    d = pd.DataFrame(dict(event_id=1, time_to_tca=[5., 4., 3., .5], risk=[-8., -7., -6., 0.], **{c: 1.0 for c in cols}))
    a, b = trend_features(d), trend_features(d.iloc[:3])
    assert a.equals(b) and np.isclose(a["tr_slope_all"].iloc[0], 1)
