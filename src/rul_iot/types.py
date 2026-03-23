from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(slots=True)
class ArtifactConfig:
    final_dataset: str
    final_window: int
    final_model: str
    use_scaler: bool
    use_rul_cap: bool
    rul_cap: float | None
    target_col: str
    sensors: list[str]
    features_per_sensor: list[str]
    feature_names: list[str]
    window_grid: list[int]
    topk: int
    var_threshold: float
    versions: dict[str, str]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArtifactConfig":
        return cls(
            final_dataset=str(data["final_dataset"]),
            final_window=int(data["final_window"]),
            final_model=str(data["final_model"]),
            use_scaler=bool(data["use_scaler"]),
            use_rul_cap=bool(data["use_rul_cap"]),
            rul_cap=None if data.get("rul_cap") is None else float(data["rul_cap"]),
            target_col=str(data["target_col"]),
            sensors=[str(sensor) for sensor in data["sensors"]],
            features_per_sensor=[str(feature) for feature in data["features_per_sensor"]],
            feature_names=[str(name) for name in data["feature_names"]],
            window_grid=[int(value) for value in data["window_grid"]],
            topk=int(data["topk"]),
            var_threshold=float(data["var_threshold"]),
            versions={str(key): str(value) for key, value in data["versions"].items()},
        )


@dataclass(slots=True)
class EngineState:
    engine_id: int
    cycle: int = 0
    health: float = 1.0
    base_degradation_rate: float = 0.0
    wear_level: float = 0.0
    operating_mode: str = "nominal"
    mode_ticks_left: int = 0
    active_anomaly: str | None = None
    anomaly_ticks_left: int = 0
    failed: bool = False
    rng_seed_offset: int = 0
    anomaly_sensors: tuple[str, ...] = ()
    anomaly_strength: float = 0.0
    stuck_sensor_values: dict[str, float] = field(default_factory=dict)
    last_sensor_values: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class TelemetryRecord:
    run_id: str
    engine_id: int
    cycle: int
    event_ts: datetime
    operating_mode: str
    os1: float
    os2: float
    os3: float
    sensor_values: dict[str, float]
    sim_true_rul: float | None = None
    health: float | None = None
    anomaly_code: str | None = None


@dataclass(slots=True)
class PredictionRecord:
    run_id: str
    engine_id: int
    cycle: int
    event_ts: datetime
    model_name: str
    window_size: int
    predicted_rul: float
    is_window_ready: bool
    telemetry_rows_used: int


@dataclass(slots=True)
class RunRecord:
    run_id: str
    started_at: datetime
    engine_count: int
    max_cycles: int
    tick_seconds: float
    finished_at: datetime | None = None
    seed: int | None = None
    status: str = "running"
    notes: str | None = None


@dataclass(slots=True)
class EngineRecord:
    run_id: str
    engine_id: int
    created_at: datetime | None = None
    base_degradation_rate: float | None = None
    initial_health: float | None = None
    failure_threshold: float | None = None


@dataclass(slots=True)
class AlertRecord:
    run_id: str
    engine_id: int
    cycle: int
    event_ts: datetime
    alert_type: str
    severity: str
    message: str
    predicted_rul: float | None = None
    health: float | None = None
    anomaly_code: str | None = None
    is_acknowledged: bool = False
