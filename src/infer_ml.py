"""Run the Phase 3 feature regressors on a recorded case."""

import numpy as np
import pandas as pd

from src.features import extract_features
from src.infer_cnn import cached_case_archive, case_paths, raw_windows
from src.ml_data import resolve_path
from src.phase2 import load_processed_windows, validate_window_config, window_config_snapshot
from src.predict import load_bis_model


ML_MODELS = ("random_forest", "hist_gradient_boosting")


def predict_ml_case(case_id, config, model_key):
    if model_key not in ML_MODELS:
        raise ValueError("Unknown Phase 3 regression model.")

    phase3 = config["phase3"]
    models = resolve_path(phase3["models_dir"])
    pilot = case_id in phase3["expected_cases"]
    directory = models / "folds" / f"test_case_{case_id:05d}" if pilot else models / "all_cases"
    artifact = load_bis_model(directory / f"{model_key}.joblib")
    metadata = artifact.metadata
    if (metadata.get("model_key") != model_key or case_id in metadata["training_cases"]
            or (pilot and metadata["test_case"] != case_id)):
        raise ValueError(f"The Phase 3 checkpoint metadata does not confirm case {case_id} was excluded from training.")

    table = pd.read_csv(resolve_path(phase3["features_csv"]))
    windows = table.loc[table["case_id"].eq(case_id)].copy()
    if windows.empty:
        windows = extract_case_features(case_id, config)
    if windows.empty:
        raise ValueError("This recording has no usable EEG feature windows.")
    windows["Predicted BIS"] = artifact.predict(windows)
    frame = windows.rename(columns={"window_end_sec": "Window end (s)", "BIS_target": "Recorded BIS"})
    role = "Held-out case checkpoint" if pilot else "Case outside the Phase 3 pilot · model trained on all pilot cases"
    return frame.sort_values("Window end (s)"), f"Phase 3 {metadata['model_label']} · {role}"


def extract_case_features(case_id, config):
    raw, _ = case_paths(config, case_id)
    waveform = raw / "eeg_primary.npz"
    if waveform.exists():
        frame, eeg, rate = raw_windows(waveform, raw / "bis.npz", config)
    else:
        archive = load_processed_windows(cached_case_archive(config, case_id))
        if archive["case_id"] != case_id:
            raise ValueError("The cached EEG windows belong to a different case.")
        validate_window_config(archive, window_config_snapshot(config))
        rate, eeg = archive["sampling_rate_hz"], archive["eeg"]
        frame = pd.DataFrame({"window_index": archive["window_index"],
                              "Window end (s)": archive["window_end_sec"], "Recorded BIS": archive["bis_target"]})
    if not np.isclose(rate, config["windows"]["expected_sampling_rate_hz"], rtol=0.02):
        raise ValueError("The EEG sampling rate does not match the Phase 3 configuration.")

    settings = config["features"]
    bands = [(name, *edges) for name, edges in settings["bands"].items()]
    rows = []
    for coordinates, segment in zip(frame.itertuples(index=False, name=None), eeg, strict=True):
        values = extract_features(segment, rate, bands, settings["welch_nperseg"],
                                  settings["welch_noverlap"], settings["welch_window"],
                                  settings["spectral_edge_fraction"])
        if all(np.isfinite(value) for value in values.values()):
            index, end, bis = coordinates
            rows.append(dict(window_index=index, window_end_sec=end, BIS_target=bis, **values))
    return pd.DataFrame(rows)
