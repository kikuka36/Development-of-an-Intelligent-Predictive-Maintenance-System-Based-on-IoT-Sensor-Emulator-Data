from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import FeatureBuilder
from .types import ArtifactConfig, TelemetryRecord


def load_artifact_config(config_path: Path) -> ArtifactConfig:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    config = ArtifactConfig.from_dict(raw)

    if config.final_model != "HistGB":
        raise ValueError(f"Unsupported final_model={config.final_model!r}; expected 'HistGB'.")
    if config.use_scaler:
        raise ValueError("The main HistGB artifact must not require a scaler.")
    if config.final_window <= 0:
        raise ValueError("final_window must be positive.")
    if not config.feature_names:
        raise ValueError("feature_names must not be empty.")
    expected_sklearn = config.versions.get("sklearn")
    runtime_sklearn = version("scikit-learn")
    if expected_sklearn and runtime_sklearn != expected_sklearn:
        raise RuntimeError(
            f"Artifact expects scikit-learn {expected_sklearn}, got {runtime_sklearn}."
        )

    return config


@dataclass(slots=True)
class ModelBundle:
    config: ArtifactConfig
    model: Any
    feature_builder: FeatureBuilder = field(init=False)

    def __post_init__(self) -> None:
        self.feature_builder = FeatureBuilder(self.config)
        expected_features = len(self.config.feature_names)
        model_features = getattr(self.model, "n_features_in_", expected_features)
        if model_features != expected_features:
            raise ValueError(
                f"Model expects {model_features} features, config defines {expected_features}."
            )

    def predict_from_rows(self, rows: list[TelemetryRecord]) -> float:
        window = self.config.final_window
        if len(rows) < window:
            raise ValueError(f"Need at least {window} telemetry rows for inference.")

        X = self.feature_builder.build_feature_vector(rows[-window:])
        prediction = float(self.model.predict(X)[0])

        lower = 0.0
        upper = self.config.rul_cap if self.config.use_rul_cap else np.inf
        return float(np.clip(prediction, lower, upper))


def load_model_bundle(config_path: Path, model_path: Path) -> ModelBundle:
    config = load_artifact_config(config_path)
    model = joblib.load(model_path)
    if not isinstance(model, HistGradientBoostingRegressor):
        raise TypeError("The production artifact must be HistGradientBoostingRegressor.")
    return ModelBundle(config=config, model=model)
