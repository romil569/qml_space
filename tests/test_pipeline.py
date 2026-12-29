import numpy as np, pytest
import main, hyperopt, quantum_model
from validation import ValidationError

CSV = str(__import__("pathlib").Path(main.__file__).parent / "sample_satellite_data.csv")


def test_no_risk_data_is_refused():
    d = main.QuantumSatelliteDetector(kaggle_csv=CSV, csv_format="mixed")
    d.generate_orbit_data()
    assert d.labels.sum() == 0
    with pytest.raises(ValidationError):
        d.prepare_data()


def test_full_pipeline_finishes(monkeypatch, tmp_path, capsys):
    """Every stage of the full run, shortened to one epoch, one trial and 250 points."""
    for name in ("OUTPUT_DIR", "HYPERPARAMS_FILE"):
        monkeypatch.setattr(main, name, str(tmp_path if name == "OUTPUT_DIR" else tmp_path / "h.json"))
    train = quantum_model.QuantumClassifier.train
    monkeypatch.setattr(quantum_model.QuantumClassifier, "train",
                        lambda self, X, y, learning_rate=.01, n_epochs=1: train(self, X, y, learning_rate, 1))
    monkeypatch.setattr(quantum_model.QuantumClassifier.save_weights, "__defaults__", (str(tmp_path / "w.json"),))
    monkeypatch.setattr(hyperopt.QuantumHyperOptimizer.save_results, "__defaults__", (str(tmp_path / "o.json"),))
    d = main.QuantumSatelliteDetector(kaggle_csv=CSV, csv_format="mixed", legacy_noise_labels=True)
    d.hyper_optimizer.n_trials = 1
    gen = d.physics.generate_kaggle_orbits
    d.physics.generate_kaggle_orbits = lambda **k: gen(**k, n_points=250)
    d.run_complete_pipeline()
    out = capsys.readouterr().out
    assert "FINAL ASSESSMENT" in out and ".4f" not in out
