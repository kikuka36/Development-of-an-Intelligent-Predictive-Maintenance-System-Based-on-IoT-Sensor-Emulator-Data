from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .types import ArtifactConfig, TelemetryRecord


@dataclass(slots=True)
class FeatureBuilder:
    config: ArtifactConfig
    feature_names: list[str] = field(init=False)
    _t_centered: np.ndarray = field(init=False, repr=False)
    _denom: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.feature_names = self._build_feature_names()
        if self.feature_names != self.config.feature_names:
            raise ValueError(
                "Feature names derived from the online builder do not match config.json."
            )

        t = np.arange(self.config.final_window, dtype=float)
        self._t_centered = t - t.mean()
        self._denom = float(np.sum(self._t_centered ** 2))
        if self._denom <= 0:
            raise ValueError("Window size must be greater than 1 to compute slope.")

    def _build_feature_names(self) -> list[str]:
        sensors = self.config.sensors
        return (
            [f"{sensor}_last" for sensor in sensors]
            + [f"{sensor}_mean" for sensor in sensors]
            + [f"{sensor}_std" for sensor in sensors]
            + [f"{sensor}_min" for sensor in sensors]
            + [f"{sensor}_max" for sensor in sensors]
            + [f"{sensor}_slope" for sensor in sensors]
        )

    def build_feature_vector(self, rows: Sequence[TelemetryRecord]) -> np.ndarray:
        if len(rows) < self.config.final_window:
            raise ValueError(
                f"At least {self.config.final_window} rows are required, got {len(rows)}."
            )

        rows = list(rows[-self.config.final_window :])
        values = np.array(
            [
                [float(record.sensor_values[sensor]) for sensor in self.config.sensors]
                for record in rows
            ],
            dtype=float,
        )

        last = values[-1, :]
        mean = values.mean(axis=0)
        std = values.std(axis=0, ddof=0)
        vmin = values.min(axis=0)
        vmax = values.max(axis=0)
        slope = (self._t_centered @ values) / self._denom

        features = np.concatenate([last, mean, std, vmin, vmax, slope], axis=0)

        if features.shape[0] != len(self.config.feature_names):
            raise ValueError(
                f"Expected {len(self.config.feature_names)} features, got {features.shape[0]}."
            )

        return features.reshape(1, -1)
