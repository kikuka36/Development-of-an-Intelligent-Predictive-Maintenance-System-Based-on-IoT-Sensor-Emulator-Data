from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone

from .settings import AppSettings
from .types import ArtifactConfig, EngineState, TelemetryRecord


@dataclass(frozen=True, slots=True)
class ModeProfile:
    name: str
    os1_range: tuple[float, float]
    os2_range: tuple[float, float]
    os3_range: tuple[float, float]
    degradation_factor: float
    sensor_bias: float


@dataclass(frozen=True, slots=True)
class SensorProfile:
    base: float
    wear_gain: float
    mode_gain: float
    noise_scale: float
    curvature: float
    os_coupling: tuple[float, float, float]


class StateBasedSimulator:
    """Synthetic FD001-like telemetry generator."""

    failure_threshold = 0.02

    def __init__(self, config: ArtifactConfig, settings: AppSettings) -> None:
        self.config = config
        self.settings = settings
        self.rng = random.Random(settings.sim_random_seed)
        self.modes = {
            "nominal": ModeProfile(
                name="nominal",
                os1_range=(-0.04, 0.05),
                os2_range=(-0.03, 0.03),
                os3_range=(99.8, 100.8),
                degradation_factor=0.95,
                sensor_bias=0.0,
            ),
            "load": ModeProfile(
                name="load",
                os1_range=(0.08, 0.22),
                os2_range=(0.03, 0.12),
                os3_range=(100.8, 101.8),
                degradation_factor=1.12,
                sensor_bias=0.8,
            ),
            "stress": ModeProfile(
                name="stress",
                os1_range=(0.22, 0.42),
                os2_range=(0.10, 0.24),
                os3_range=(101.7, 102.8),
                degradation_factor=1.34,
                sensor_bias=1.5,
            ),
        }
        self.sensor_profiles = self._build_sensor_profiles()

    def create_engine_states(self, engine_count: int) -> list[EngineState]:
        states: list[EngineState] = []
        for engine_id in range(1, engine_count + 1):
            base_deg = self.rng.uniform(0.0034, 0.0066)
            initial_wear = self.rng.uniform(0.0, 0.07)
            states.append(
                EngineState(
                    engine_id=engine_id,
                    cycle=0,
                    health=max(0.0, 1.0 - initial_wear),
                    base_degradation_rate=base_deg,
                    wear_level=initial_wear,
                    operating_mode="nominal",
                    mode_ticks_left=0,
                    rng_seed_offset=engine_id * 10_000,
                )
            )
        return states

    def step(self, state: EngineState) -> TelemetryRecord:
        if state.failed:
            raise ValueError(f"Engine {state.engine_id} is already marked as failed.")

        self._rotate_mode_if_needed(state)
        self._start_anomaly_if_needed(state)

        mode = self.modes[state.operating_mode]
        os1 = self._uniform_with_jitter(*mode.os1_range, jitter=0.01)
        os2 = self._uniform_with_jitter(*mode.os2_range, jitter=0.008)
        os3 = self._uniform_with_jitter(*mode.os3_range, jitter=0.05)

        row_anomaly_code = state.active_anomaly
        anomaly_factor = {"spike": 1.05, "drift": 1.18, "stuck": 1.08}.get(state.active_anomaly, 1.0)
        effective_deg_rate = state.base_degradation_rate * mode.degradation_factor * anomaly_factor

        state.cycle += 1
        state.wear_level += effective_deg_rate
        state.health = max(0.0, 1.0 - state.wear_level)
        sim_true_rul = float(max(0, round((1.0 - state.wear_level) / max(effective_deg_rate, 1e-6))))

        sensor_values: dict[str, float] = {}
        for sensor_name in self.config.sensors:
            profile = self.sensor_profiles[sensor_name]
            mode_offset = profile.mode_gain * mode.sensor_bias
            os_component = (
                profile.os_coupling[0] * os1
                + profile.os_coupling[1] * os2
                + profile.os_coupling[2] * (os3 - 100.0)
            )
            wear_component = profile.wear_gain * state.wear_level
            nonlinear_component = math.copysign(profile.curvature * (state.wear_level ** 2), profile.wear_gain)
            noise = self.rng.gauss(0.0, profile.noise_scale)
            raw_value = profile.base + mode_offset + os_component + wear_component + nonlinear_component + noise
            sensor_values[sensor_name] = self._apply_anomaly(sensor_name, raw_value, state, profile)

        state.last_sensor_values = sensor_values.copy()
        state.mode_ticks_left -= 1
        self._advance_anomaly(state)

        return TelemetryRecord(
            run_id="",
            engine_id=state.engine_id,
            cycle=state.cycle,
            event_ts=datetime.now(timezone.utc),
            operating_mode=state.operating_mode,
            os1=os1,
            os2=os2,
            os3=os3,
            sensor_values=sensor_values,
            sim_true_rul=sim_true_rul,
            health=state.health,
            anomaly_code=row_anomaly_code,
        )

    def _build_sensor_profiles(self) -> dict[str, SensorProfile]:
        defaults = {
            "s2": SensorProfile(642.0, -1.4, 0.20, 0.08, 0.35, (0.8, -0.4, 0.04)),
            "s3": SensorProfile(1588.0, -22.0, 0.65, 0.55, 1.20, (5.2, -2.0, 0.30)),
            "s4": SensorProfile(1402.0, -18.0, 0.75, 0.50, 1.10, (4.2, -1.5, 0.25)),
            "s6": SensorProfile(14.7, 0.90, 0.08, 0.03, 0.10, (0.4, 0.2, 0.01)),
            "s7": SensorProfile(21.6, 1.10, 0.10, 0.03, 0.10, (0.3, 0.3, 0.01)),
            "s8": SensorProfile(554.0, -5.4, 0.55, 0.20, 0.70, (1.2, -0.6, 0.08)),
            "s9": SensorProfile(2388.0, 25.0, 1.20, 0.80, 1.60, (8.0, 2.4, 0.35)),
            "s11": SensorProfile(47.3, -1.6, 0.16, 0.03, 0.12, (0.4, -0.2, 0.02)),
            "s12": SensorProfile(521.0, -7.0, 0.50, 0.18, 0.55, (1.5, -0.7, 0.05)),
            "s13": SensorProfile(2388.1, 18.0, 0.90, 0.60, 1.20, (6.5, 1.5, 0.20)),
            "s14": SensorProfile(8135.0, 58.0, 3.10, 1.60, 3.20, (12.0, 5.0, 0.85)),
            "s15": SensorProfile(8.4, 0.22, 0.03, 0.01, 0.03, (0.1, 0.06, 0.003)),
            "s17": SensorProfile(392.0, -6.2, 0.42, 0.16, 0.45, (1.0, -0.4, 0.05)),
            "s20": SensorProfile(38.9, 1.3, 0.12, 0.03, 0.10, (0.4, 0.3, 0.01)),
            "s21": SensorProfile(23.3, 0.85, 0.08, 0.02, 0.08, (0.2, 0.2, 0.008)),
        }
        return {sensor: defaults[sensor] for sensor in self.config.sensors}

    def _rotate_mode_if_needed(self, state: EngineState) -> None:
        if state.mode_ticks_left > 0:
            return

        mode_name = self.rng.choices(
            population=["nominal", "load", "stress"],
            weights=[0.58, 0.28, 0.14],
            k=1,
        )[0]
        state.operating_mode = mode_name
        state.mode_ticks_left = self.rng.randint(
            self.settings.sim_mode_min_duration,
            self.settings.sim_mode_max_duration,
        )

    def _start_anomaly_if_needed(self, state: EngineState) -> None:
        if state.active_anomaly is not None:
            return
        if self.rng.random() >= self.settings.sim_anomaly_prob:
            return

        anomaly_name = self.rng.choices(
            population=["spike", "drift", "stuck"],
            weights=[0.40, 0.35, 0.25],
            k=1,
        )[0]
        if anomaly_name == "stuck" and not state.last_sensor_values:
            return

        sensor_count = self.rng.randint(2, min(4, len(self.config.sensors)))
        state.active_anomaly = anomaly_name
        state.anomaly_ticks_left = self.rng.randint(3, 8)
        state.anomaly_sensors = tuple(self.rng.sample(self.config.sensors, k=sensor_count))
        state.anomaly_strength = self.rng.uniform(1.2, 3.0)
        state.stuck_sensor_values = (
            {sensor: state.last_sensor_values[sensor] for sensor in state.anomaly_sensors}
            if anomaly_name == "stuck"
            else {}
        )

    def _advance_anomaly(self, state: EngineState) -> None:
        if state.active_anomaly is None:
            return

        state.anomaly_ticks_left -= 1
        if state.anomaly_ticks_left > 0:
            return

        state.active_anomaly = None
        state.anomaly_sensors = ()
        state.anomaly_strength = 0.0
        state.stuck_sensor_values = {}

    def _apply_anomaly(
        self,
        sensor_name: str,
        raw_value: float,
        state: EngineState,
        profile: SensorProfile,
    ) -> float:
        anomaly = state.active_anomaly
        if anomaly is None or sensor_name not in state.anomaly_sensors:
            return raw_value

        if anomaly == "spike":
            direction = 1.0 if self.rng.random() >= 0.35 else -1.0
            return raw_value + direction * state.anomaly_strength * profile.noise_scale * 10.0

        if anomaly == "drift":
            progress = 1.0 - (state.anomaly_ticks_left / max(state.anomaly_ticks_left + 1, 1))
            direction = 1.0 if profile.wear_gain >= 0 else -1.0
            return raw_value + direction * progress * state.anomaly_strength * profile.noise_scale * 6.0

        if anomaly == "stuck":
            return state.stuck_sensor_values.get(sensor_name, raw_value)

        return raw_value

    def _uniform_with_jitter(self, left: float, right: float, *, jitter: float) -> float:
        return self.rng.uniform(left, right) + self.rng.gauss(0.0, jitter)
