"""Hand-made toy rows, used only to test the code. They never enter any reported result."""
import numpy as np, pandas as pd
from esa import data, metrics


def toy():
    return pd.DataFrame([
        (1, 5.0, -8.0, 900.), (1, 2.5, -6.5, 700.), (1, 1.9, -4.0, 50.), (1, 0.2, -5.0, 40.),
        (2, 3.0, -9.0, 5000.), (2, 0.5, -30.0, 6000.),
        (3, 1.5, -7.0, 100.), (3, 0.3, -7.0, 100.),   # nothing before the cutoff
        (4, 4.0, -7.0, 100.), (4, 3.0, -7.5, 100.),   # no final warning near approach
    ], columns=["event_id", "time_to_tca", "risk", "miss_distance"])


def test_events_use_only_early_warnings():
    X, r = data.build_events(toy())
    assert list(X.index) == [1, 2] and list(r) == [-5.0, -30.0]
    assert X.loc[1, "risk"] == -6.5 and X.loc[1, "risk_max"] == -6.5 and X.loc[1, "miss_distance"] == 700
    assert X.loc[1, "risk_last_step"] == 1.5 and X.loc[2, "risk_last_step"] == 0


def test_changing_late_warnings_never_changes_features():
    d = toy(); base, _ = data.build_events(d)
    d.loc[d.time_to_tca < 2, ["miss_distance"]] = 1e9
    pd.testing.assert_frame_equal(base, data.build_events(d)[0])


def test_challenge_score_and_threshold():
    assert metrics.challenge_score([-5, -8], [-5, -9]) == 0
    assert np.isinf(metrics.challenge_score([-5, -8], [-9, -9]))
    assert np.isclose(metrics.challenge_score([-5, -4, -8], [-5, -5, -7]), .5)
    y, p = np.array([0, 0, 1, 1]), np.array([.1, .4, .4, .9])
    assert metrics.best_threshold(y, p) == .4
