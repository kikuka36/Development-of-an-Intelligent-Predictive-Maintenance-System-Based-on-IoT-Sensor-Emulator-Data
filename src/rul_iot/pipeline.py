from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .db import PostgresRepository
from .model import ModelBundle
from .run_control import read_control_state, update_control_state
from .settings import AppSettings
from .simulator import StateBasedSimulator
from .types import AlertRecord, EngineRecord, EngineState, PredictionRecord, RunRecord


class OnlinePipeline:
    LOW_RUL_THRESHOLD = 25.0

    def __init__(
        self,
        settings: AppSettings,
        repository: PostgresRepository,
        model_bundle: ModelBundle,
        simulator: StateBasedSimulator,
        control_file: str | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.model_bundle = model_bundle
        self.simulator = simulator
        self.control_file = None if control_file is None else Path(control_file)
        self.run_id = str(uuid4())
        self.logger = logging.getLogger(self.__class__.__name__)
        self.window_not_ready_alerted: set[int] = set()
        self.last_anomaly_by_engine: dict[int, str | None] = {}
        self.low_rul_active: set[int] = set()
        self.engine_failed_alerted: set[int] = set()

    def run(self) -> None:
        self.repository.init_connection()
        run_started_at = datetime.now(timezone.utc)
        final_status = "finished"
        final_notes: str | None = None

        try:
            self.repository.insert_run(
                RunRecord(
                    run_id=self.run_id,
                    started_at=run_started_at,
                    engine_count=self.settings.sim_engine_count,
                    max_cycles=self.settings.sim_max_cycles,
                    tick_seconds=self.settings.sim_tick_seconds,
                    seed=self.settings.sim_random_seed,
                )
            )
            self._write_control_state(
                run_id=self.run_id,
                pid=os.getpid(),
                state="running",
            )
            states = self.simulator.create_engine_states(self.settings.sim_engine_count)
            for state in states:
                self.repository.insert_engine(
                    EngineRecord(
                        run_id=self.run_id,
                        engine_id=state.engine_id,
                        created_at=run_started_at,
                        base_degradation_rate=state.base_degradation_rate,
                        initial_health=state.health,
                        failure_threshold=self.simulator.failure_threshold,
                    )
                )

            window = self.model_bundle.config.final_window
            model_name = self.model_bundle.config.final_model

            self.logger.info(
                "Starting online pipeline for %s engines, max_cycles=%s, window=%s",
                self.settings.sim_engine_count,
                self.settings.sim_max_cycles,
                window,
            )

            for _ in range(self.settings.sim_max_cycles):
                control_decision = self._apply_control_commands()
                if control_decision == "stop":
                    final_status = "stopped"
                    final_notes = "stopped from dashboard"
                    break

                active_states = [state for state in states if not state.failed]
                if not active_states:
                    self.logger.info("All engines reached the failure threshold. Stopping.")
                    break

                for state in active_states:
                    self._process_engine_tick(state, model_name, window)

                if self.settings.sim_tick_seconds > 0:
                    time.sleep(self.settings.sim_tick_seconds)
        except Exception as exc:
            final_status = "failed"
            final_notes = str(exc)
            self._write_control_state(
                run_id=self.run_id,
                pid=os.getpid(),
                state="failed",
            )
            raise
        finally:
            try:
                self.repository.finish_run(
                    run_id=self.run_id,
                    status=final_status,
                    notes=final_notes,
                )
            finally:
                if final_status in {"finished", "failed", "stopped"}:
                    self._write_control_state(
                        run_id=self.run_id,
                        pid=os.getpid(),
                        state=final_status,
                        requested_action="none",
                    )
                self.repository.close()

    def _write_control_state(self, **updates: object) -> None:
        if self.control_file is None:
            return
        update_control_state(self.control_file, **updates)

    def _apply_control_commands(self) -> str:
        if self.control_file is None:
            return "continue"

        while True:
            control_state = read_control_state(self.control_file)
            if control_state is None:
                return "continue"

            requested_action = str(control_state.get("requested_action", "none"))
            if requested_action == "pause":
                self._write_control_state(
                    run_id=self.run_id,
                    pid=os.getpid(),
                    state="paused",
                )
                time.sleep(0.25)
                continue

            if requested_action == "resume":
                self._write_control_state(
                    run_id=self.run_id,
                    pid=os.getpid(),
                    state="running",
                    requested_action="none",
                )
                return "continue"

            if requested_action == "stop":
                self._write_control_state(
                    run_id=self.run_id,
                    pid=os.getpid(),
                    state="stopping",
                )
                return "stop"
            return "continue"

    def _process_engine_tick(self, state: EngineState, model_name: str, window: int) -> None:
        telemetry = self.simulator.step(state)
        telemetry.run_id = self.run_id
        self.repository.insert_telemetry(telemetry)
        rows = self.repository.fetch_latest_telemetry(self.run_id, state.engine_id, window)

        if len(rows) < window:
            prediction_value = -1.0
            is_window_ready = False
        else:
            prediction_value = self.model_bundle.predict_from_rows(rows)
            is_window_ready = True

        prediction = PredictionRecord(
            run_id=self.run_id,
            engine_id=telemetry.engine_id,
            cycle=telemetry.cycle,
            event_ts=telemetry.event_ts,
            model_name=model_name,
            window_size=window,
            predicted_rul=prediction_value,
            is_window_ready=is_window_ready,
            telemetry_rows_used=len(rows),
        )
        self.repository.insert_prediction(prediction)
        self._maybe_insert_window_not_ready_alert(telemetry.engine_id, telemetry.cycle, telemetry.event_ts, len(rows), window)
        self._maybe_insert_anomaly_alert(
            engine_id=telemetry.engine_id,
            cycle=telemetry.cycle,
            event_ts=telemetry.event_ts,
            anomaly_code=telemetry.anomaly_code,
            predicted_rul=prediction_value if is_window_ready else None,
            health=telemetry.health,
        )
        self._maybe_insert_low_rul_alert(
            engine_id=telemetry.engine_id,
            cycle=telemetry.cycle,
            event_ts=telemetry.event_ts,
            predicted_rul=prediction_value,
            is_window_ready=is_window_ready,
            health=telemetry.health,
        )

        if state.health <= self.simulator.failure_threshold:
            self._maybe_insert_engine_failed_alert(
                engine_id=telemetry.engine_id,
                cycle=telemetry.cycle,
                event_ts=telemetry.event_ts,
                predicted_rul=prediction_value if is_window_ready else None,
                health=telemetry.health,
            )
            state.failed = True
            self.logger.info(
                "Engine %s marked as failed at cycle=%s, predicted_rul=%.2f, sim_true_rul=%.2f",
                telemetry.engine_id,
                telemetry.cycle,
                prediction_value,
                telemetry.sim_true_rul if telemetry.sim_true_rul is not None else -1.0,
            )
            return

        self.logger.info(
            "engine=%s cycle=%s mode=%s anomaly=%s rows=%s window_ready=%s predicted_rul=%.2f sim_true_rul=%.2f health=%.3f",
            telemetry.engine_id,
            telemetry.cycle,
            telemetry.operating_mode,
            telemetry.anomaly_code or "-",
            len(rows),
            is_window_ready,
            prediction_value,
            telemetry.sim_true_rul if telemetry.sim_true_rul is not None else -1.0,
            telemetry.health if telemetry.health is not None else -1.0,
        )

    def _maybe_insert_window_not_ready_alert(
        self,
        engine_id: int,
        cycle: int,
        event_ts: datetime,
        rows_collected: int,
        window: int,
    ) -> None:
        if rows_collected >= window or engine_id in self.window_not_ready_alerted:
            return

        self.window_not_ready_alerted.add(engine_id)
        self.repository.insert_alert(
            AlertRecord(
                run_id=self.run_id,
                engine_id=engine_id,
                cycle=cycle,
                event_ts=event_ts,
                alert_type="window_not_ready",
                severity="info",
                message=f"Window is not ready yet for engine {engine_id}: {rows_collected}/{window} rows collected",
            )
        )

    def _maybe_insert_anomaly_alert(
        self,
        engine_id: int,
        cycle: int,
        event_ts: datetime,
        anomaly_code: str | None,
        predicted_rul: float | None,
        health: float | None,
    ) -> None:
        previous_code = self.last_anomaly_by_engine.get(engine_id)
        self.last_anomaly_by_engine[engine_id] = anomaly_code

        if anomaly_code is None or anomaly_code == previous_code:
            return

        self.repository.insert_alert(
            AlertRecord(
                run_id=self.run_id,
                engine_id=engine_id,
                cycle=cycle,
                event_ts=event_ts,
                alert_type="anomaly_detected",
                severity="warning",
                message=f"Anomaly {anomaly_code} detected for engine {engine_id} at cycle {cycle}",
                predicted_rul=predicted_rul,
                health=health,
                anomaly_code=anomaly_code,
            )
        )

    def _maybe_insert_low_rul_alert(
        self,
        engine_id: int,
        cycle: int,
        event_ts: datetime,
        predicted_rul: float,
        is_window_ready: bool,
        health: float | None,
    ) -> None:
        if not is_window_ready:
            return

        if predicted_rul >= self.LOW_RUL_THRESHOLD:
            self.low_rul_active.discard(engine_id)
            return

        if engine_id in self.low_rul_active:
            return

        self.low_rul_active.add(engine_id)
        self.repository.insert_alert(
            AlertRecord(
                run_id=self.run_id,
                engine_id=engine_id,
                cycle=cycle,
                event_ts=event_ts,
                alert_type="low_rul",
                severity="warning",
                message=(
                    f"Predicted RUL dropped below {self.LOW_RUL_THRESHOLD:.0f} "
                    f"for engine {engine_id} at cycle {cycle}"
                ),
                predicted_rul=predicted_rul,
                health=health,
            )
        )

    def _maybe_insert_engine_failed_alert(
        self,
        engine_id: int,
        cycle: int,
        event_ts: datetime,
        predicted_rul: float | None,
        health: float | None,
    ) -> None:
        if engine_id in self.engine_failed_alerted:
            return

        self.engine_failed_alerted.add(engine_id)
        self.repository.insert_alert(
            AlertRecord(
                run_id=self.run_id,
                engine_id=engine_id,
                cycle=cycle,
                event_ts=event_ts,
                alert_type="engine_failed",
                severity="critical",
                message=f"Engine {engine_id} failed at cycle {cycle}",
                predicted_rul=predicted_rul,
                health=health,
            )
        )
