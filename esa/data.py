"""Load the ESA Collision Avoidance Challenge data as one row per close-approach event.

Data: ESA, "Collision Avoidance Challenge - Dataset" (CC BY 4.0),
https://zenodo.org/records/4463683
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "esa"
HIGH_RISK = -6.0          # log10 of the final collision probability
CUTOFF_DAYS = 2.0         # only warnings issued at least this long before closest approach
FINAL_WITHIN_DAYS = 1.0   # the label must come from a warning this close to closest approach


def read_csv(name):
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the dataset zip from "
            f"https://zenodo.org/records/4463683 and extract the CSV files (train_data.csv is inside train_data.zip) into {DATA_DIR}")
    return pd.read_csv(path)


def usable_warnings(cdms):
    """Warnings a forecaster could have seen. Everything later than the cutoff is dropped."""
    return cdms[cdms["time_to_tca"] >= CUTOFF_DAYS]


def final_risk(cdms):
    """Risk in each event's last warning, for events whose last warning is close to approach."""
    last = cdms.sort_values("time_to_tca").groupby("event_id").first()
    return last.loc[last["time_to_tca"] <= FINAL_WITHIN_DAYS, "risk"].rename("final_risk")


def build_events(cdms, labels=None):
    """Return (features, final_risk), indexed by event_id.

    Features come only from usable_warnings: every numeric column of the latest usable
    warning, plus how the risk and miss distance evolved up to that point.
    """
    labels = final_risk(cdms) if labels is None else labels
    seen = usable_warnings(cdms).sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    g = seen.groupby("event_id")
    latest = g.tail(1).set_index("event_id")
    X = latest.drop(columns=["mission_id"], errors="ignore").select_dtypes("number").copy()
    if "c_object_type" in latest:
        X = X.join(pd.get_dummies(latest["c_object_type"], prefix="c_type", dtype=float))
    X["n_warnings"] = g.size()
    X["risk_mean"], X["risk_max"], X["risk_min"] = g["risk"].mean(), g["risk"].max(), g["risk"].min()
    X["risk_std"] = g["risk"].std().fillna(0)
    X["risk_change"] = g["risk"].last() - g["risk"].first()
    prev = g["risk"].nth(-2)
    prev.index = seen.loc[prev.index, "event_id"]
    X["risk_last_step"] = (X["risk"] - prev).fillna(0)
    if "miss_distance" in X:
        X["miss_change"] = g["miss_distance"].last() - g["miss_distance"].first()
    ids = X.index.intersection(labels.index)
    return X.loc[ids].replace([np.inf, -np.inf], np.nan), labels.loc[ids]
