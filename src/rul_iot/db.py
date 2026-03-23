from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable

from .types import AlertRecord, EngineRecord, PredictionRecord, RunRecord, TelemetryRecord


def _load_psycopg() -> tuple[Any, Any]:
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(
            "psycopg is not installed. Install dependencies from requirements.txt before using PostgreSQL features."
        ) from exc
    return psycopg, dict_row


class PostgresRepository:
    def __init__(self, database_url: str, sensors: Iterable[str]) -> None:
        self.database_url = database_url
        self.sensors = list(sensors)
        self.connection: Any | None = None

    def init_connection(self) -> None:
        psycopg, dict_row = _load_psycopg()
        self.connection = psycopg.connect(
            self.database_url,
            autocommit=True,
            row_factory=dict_row,
        )

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def insert_run(self, record: RunRecord) -> None:
        connection = self._require_connection()
        sql = """
            INSERT INTO runs (
                run_id,
                started_at,
                finished_at,
                seed,
                engine_count,
                max_cycles,
                tick_seconds,
                status,
                notes
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (run_id) DO NOTHING
        """
        values = (
            record.run_id,
            record.started_at,
            record.finished_at,
            record.seed,
            record.engine_count,
            record.max_cycles,
            record.tick_seconds,
            record.status,
            record.notes,
        )
        with connection.cursor() as cursor:
            cursor.execute(sql, values)

    def finish_run(
        self,
        run_id: str,
        status: str,
        finished_at: datetime | None = None,
        notes: str | None = None,
    ) -> None:
        connection = self._require_connection()
        sql = """
            UPDATE runs
            SET finished_at = %s,
                status = %s,
                notes = COALESCE(%s, notes)
            WHERE run_id = %s
        """
        values = (
            finished_at or datetime.now(timezone.utc),
            status,
            notes,
            run_id,
        )
        with connection.cursor() as cursor:
            cursor.execute(sql, values)

    def insert_engine(self, record: EngineRecord) -> None:
        connection = self._require_connection()
        sql = """
            INSERT INTO engines (
                run_id,
                engine_id,
                created_at,
                base_degradation_rate,
                initial_health,
                failure_threshold
            )
            VALUES (%s, %s, COALESCE(%s, NOW()), %s, %s, %s)
            ON CONFLICT (run_id, engine_id) DO NOTHING
        """
        values = (
            record.run_id,
            record.engine_id,
            record.created_at,
            record.base_degradation_rate,
            record.initial_health,
            record.failure_threshold,
        )
        with connection.cursor() as cursor:
            cursor.execute(sql, values)

    def insert_alert(self, record: AlertRecord) -> None:
        connection = self._require_connection()
        sql = """
            INSERT INTO alerts (
                run_id,
                engine_id,
                cycle,
                event_ts,
                alert_type,
                severity,
                message,
                predicted_rul,
                health,
                anomaly_code,
                is_acknowledged
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        values = (
            record.run_id,
            record.engine_id,
            record.cycle,
            record.event_ts,
            record.alert_type,
            record.severity,
            record.message,
            record.predicted_rul,
            record.health,
            record.anomaly_code,
            record.is_acknowledged,
        )
        with connection.cursor() as cursor:
            cursor.execute(sql, values)

    def insert_telemetry(self, record: TelemetryRecord) -> None:
        connection = self._require_connection()
        columns = [
            "run_id",
            "engine_id",
            "cycle",
            "event_ts",
            "operating_mode",
            "os1",
            "os2",
            "os3",
            *self.sensors,
            "sim_true_rul",
            "health",
            "anomaly_code",
        ]
        values = [
            record.run_id,
            record.engine_id,
            record.cycle,
            record.event_ts,
            record.operating_mode,
            record.os1,
            record.os2,
            record.os3,
            *[record.sensor_values[sensor] for sensor in self.sensors],
            record.sim_true_rul,
            record.health,
            record.anomaly_code,
        ]
        placeholders = ", ".join(["%s"] * len(columns))
        sql = (
            f"INSERT INTO telemetry_readings ({', '.join(columns)}) "
            f"VALUES ({placeholders}) "
            "ON CONFLICT (run_id, engine_id, cycle) DO NOTHING"
        )
        with connection.cursor() as cursor:
            cursor.execute(sql, values)

    def fetch_latest_telemetry(self, run_id: str, engine_id: int, limit: int) -> list[TelemetryRecord]:
        connection = self._require_connection()
        columns = [
            "run_id",
            "engine_id",
            "cycle",
            "event_ts",
            "operating_mode",
            "os1",
            "os2",
            "os3",
            *self.sensors,
            "sim_true_rul",
            "health",
            "anomaly_code",
        ]
        sql = (
            f"SELECT {', '.join(columns)} "
            "FROM telemetry_readings "
            "WHERE run_id = %s AND engine_id = %s "
            "ORDER BY cycle DESC "
            "LIMIT %s"
        )
        with connection.cursor() as cursor:
            cursor.execute(sql, (run_id, engine_id, limit))
            rows = cursor.fetchall()

        rows.reverse()
        return [self._telemetry_from_row(row) for row in rows]

    def insert_prediction(self, record: PredictionRecord) -> None:
        connection = self._require_connection()
        sql = """
            INSERT INTO prediction_results (
                run_id,
                engine_id,
                cycle,
                event_ts,
                model_name,
                window_size,
                predicted_rul,
                is_window_ready,
                telemetry_rows_used
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (run_id, engine_id, cycle, model_name) DO NOTHING
        """
        values = (
            record.run_id,
            record.engine_id,
            record.cycle,
            record.event_ts,
            record.model_name,
            record.window_size,
            record.predicted_rul,
            record.is_window_ready,
            record.telemetry_rows_used,
        )
        with connection.cursor() as cursor:
            cursor.execute(sql, values)

    def count_predictions(self) -> int:
        connection = self._require_connection()
        with connection.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) AS count FROM prediction_results")
            row = cursor.fetchone()
        return int(row["count"])

    def _telemetry_from_row(self, row: dict) -> TelemetryRecord:
        return TelemetryRecord(
            run_id=str(row["run_id"]),
            engine_id=int(row["engine_id"]),
            cycle=int(row["cycle"]),
            event_ts=row["event_ts"],
            operating_mode=str(row["operating_mode"]),
            os1=float(row["os1"]),
            os2=float(row["os2"]),
            os3=float(row["os3"]),
            sensor_values={sensor: float(row[sensor]) for sensor in self.sensors},
            sim_true_rul=None if row["sim_true_rul"] is None else float(row["sim_true_rul"]),
            health=None if row["health"] is None else float(row["health"]),
            anomaly_code=None if row["anomaly_code"] is None else str(row["anomaly_code"]),
        )

    def _require_connection(self) -> Any:
        if self.connection is None:
            raise RuntimeError("Database connection is not initialized. Call init_connection() first.")
        return self.connection
