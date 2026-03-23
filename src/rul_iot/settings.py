from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - fallback for bare environments
    def load_dotenv(*_args: object, **_kwargs: object) -> bool:
        return False


def _to_int(value: str | None, default: int) -> int:
    return default if value is None else int(value)


def _to_float(value: str | None, default: float) -> float:
    return default if value is None else float(value)


@dataclass(slots=True)
class AppSettings:
    project_root: Path
    database_url: str
    model_config_path: Path
    model_joblib_path: Path
    sim_engine_count: int
    sim_max_cycles: int
    sim_tick_seconds: float
    sim_random_seed: int
    sim_anomaly_prob: float
    sim_mode_min_duration: int
    sim_mode_max_duration: int

    @classmethod
    def from_env(cls) -> "AppSettings":
        project_root = Path(__file__).resolve().parents[2]
        load_dotenv(project_root / ".env")

        def resolve_path(raw_path: str) -> Path:
            path = Path(raw_path)
            return path if path.is_absolute() else (project_root / path)

        return cls(
            project_root=project_root,
            database_url=os.getenv(
                "DATABASE_URL",
                "postgresql://postgres:postgres@localhost:5432/rul_iot",
            ),
            model_config_path=resolve_path(
                os.getenv(
                    "MODEL_CONFIG_PATH",
                    "research/artifacts_rul_model/config.json",
                )
            ),
            model_joblib_path=resolve_path(
                os.getenv(
                    "MODEL_JOBLIB_PATH",
                    "research/artifacts_rul_model/rul_model.joblib",
                )
            ),
            sim_engine_count=_to_int(os.getenv("SIM_ENGINE_COUNT"), 5),
            sim_max_cycles=_to_int(os.getenv("SIM_MAX_CYCLES"), 180),
            sim_tick_seconds=_to_float(os.getenv("SIM_TICK_SECONDS"), 0.2),
            sim_random_seed=_to_int(os.getenv("SIM_RANDOM_SEED"), 42),
            sim_anomaly_prob=_to_float(os.getenv("SIM_ANOMALY_PROB"), 0.04),
            sim_mode_min_duration=_to_int(os.getenv("SIM_MODE_MIN_DURATION"), 8),
            sim_mode_max_duration=_to_int(os.getenv("SIM_MODE_MAX_DURATION"), 20),
        )

    def with_overrides(
        self,
        *,
        sim_engine_count: int | None = None,
        sim_max_cycles: int | None = None,
        sim_tick_seconds: float | None = None,
        sim_random_seed: int | None = None,
    ) -> "AppSettings":
        return replace(
            self,
            sim_engine_count=self.sim_engine_count if sim_engine_count is None else sim_engine_count,
            sim_max_cycles=self.sim_max_cycles if sim_max_cycles is None else sim_max_cycles,
            sim_tick_seconds=self.sim_tick_seconds if sim_tick_seconds is None else sim_tick_seconds,
            sim_random_seed=self.sim_random_seed if sim_random_seed is None else sim_random_seed,
        )
