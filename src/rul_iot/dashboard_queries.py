from __future__ import annotations

from typing import Any
from uuid import UUID


def _load_psycopg() -> tuple[Any, Any]:
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(
            "psycopg is not installed. Install dependencies from requirements.txt before using dashboard features."
        ) from exc
    return psycopg, dict_row


def _connect(database_url: str) -> Any:
    psycopg, dict_row = _load_psycopg()
    return psycopg.connect(
        database_url,
        autocommit=True,
        row_factory=dict_row,
    )


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in row.items():
        normalized[key] = str(value) if isinstance(value, UUID) else value
    return normalized


def _fetch_all(database_url: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with _connect(database_url) as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            rows = cursor.fetchall()
    return [_normalize_row(dict(row)) for row in rows]


def _fetch_one(database_url: str, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
    with _connect(database_url) as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            row = cursor.fetchone()
    return None if row is None else _normalize_row(dict(row))


def list_runs(database_url: str, limit: int = 100) -> list[dict[str, Any]]:
    sql = """
        SELECT run_id, started_at, finished_at, seed, engine_count, max_cycles, tick_seconds, status, notes
        FROM runs
        ORDER BY started_at DESC
        LIMIT %s
    """
    return _fetch_all(database_url, sql, (limit,))


def get_runs_table(database_url: str, limit: int = 100) -> list[dict[str, Any]]:
    return list_runs(database_url, limit=limit)


def list_engines(database_url: str, run_id: str) -> list[dict[str, Any]]:
    sql = """
        SELECT id, run_id, engine_id, created_at, base_degradation_rate, initial_health, failure_threshold
        FROM engines
        WHERE run_id = %s
        ORDER BY engine_id ASC
    """
    return _fetch_all(database_url, sql, (run_id,))


def get_run_summary(database_url: str, run_id: str) -> dict[str, Any] | None:
    sql = """
        SELECT
            r.run_id,
            r.started_at,
            r.finished_at,
            r.seed,
            r.engine_count,
            r.max_cycles,
            r.tick_seconds,
            r.status,
            r.notes,
            COALESCE(a.alert_count, 0) AS alert_count
        FROM runs r
        LEFT JOIN LATERAL (
            SELECT COUNT(*) AS alert_count
            FROM alerts
            WHERE run_id = r.run_id
        ) a ON TRUE
        WHERE r.run_id = %s
    """
    return _fetch_one(database_url, sql, (run_id,))


def get_engine_summary(database_url: str, run_id: str, engine_id: int) -> dict[str, Any] | None:
    sql = """
        SELECT
            e.run_id,
            e.engine_id,
            e.created_at,
            e.base_degradation_rate,
            e.initial_health,
            e.failure_threshold,
            t.latest_cycle,
            t.latest_health,
            t.latest_true_rul,
            t.latest_operating_mode,
            t.latest_anomaly_code,
            p.latest_predicted_rul,
            p.latest_prediction_cycle,
            COALESCE(a.alert_count, 0) AS alert_count
        FROM engines e
        LEFT JOIN LATERAL (
            SELECT
                cycle AS latest_cycle,
                health AS latest_health,
                sim_true_rul AS latest_true_rul,
                operating_mode AS latest_operating_mode,
                anomaly_code AS latest_anomaly_code
            FROM telemetry_readings
            WHERE run_id = e.run_id AND engine_id = e.engine_id
            ORDER BY cycle DESC
            LIMIT 1
        ) t ON TRUE
        LEFT JOIN LATERAL (
            SELECT
                cycle AS latest_prediction_cycle,
                predicted_rul AS latest_predicted_rul
            FROM prediction_results
            WHERE run_id = e.run_id
              AND engine_id = e.engine_id
              AND is_window_ready = TRUE
            ORDER BY cycle DESC
            LIMIT 1
        ) p ON TRUE
        LEFT JOIN LATERAL (
            SELECT COUNT(*) AS alert_count
            FROM alerts
            WHERE run_id = e.run_id AND engine_id = e.engine_id
        ) a ON TRUE
        WHERE e.run_id = %s AND e.engine_id = %s
    """
    return _fetch_one(database_url, sql, (run_id, engine_id))


def get_predictions(
    database_url: str,
    run_id: str,
    engine_id: int,
    ready_only: bool = True,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    where_clause = """
        WHERE run_id = %s
          AND engine_id = %s
    """
    params: list[Any] = [run_id, engine_id]
    if ready_only:
        where_clause += " AND is_window_ready = TRUE"
    params.append(limit)
    sql = f"""
        SELECT *
        FROM (
            SELECT
                id,
                run_id,
                engine_id,
                cycle,
                event_ts,
                model_name,
                window_size,
                predicted_rul,
                is_window_ready,
                telemetry_rows_used
            FROM prediction_results
            {where_clause}
            ORDER BY cycle DESC
            LIMIT %s
        ) AS recent_predictions
        ORDER BY cycle ASC
    """
    return _fetch_all(database_url, sql, tuple(params))


def get_telemetry(
    database_url: str,
    run_id: str,
    engine_id: int,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    sql = """
        SELECT *
        FROM (
            SELECT
                id,
                run_id,
                engine_id,
                cycle,
                event_ts,
                operating_mode,
                os1,
                os2,
                os3,
                s2,
                s3,
                s4,
                s6,
                s7,
                s8,
                s9,
                s11,
                s12,
                s13,
                s14,
                s15,
                s17,
                s20,
                s21,
                sim_true_rul,
                health,
                anomaly_code
            FROM telemetry_readings
            WHERE run_id = %s
              AND engine_id = %s
            ORDER BY cycle DESC
            LIMIT %s
        ) AS recent_telemetry
        ORDER BY cycle ASC
    """
    return _fetch_all(database_url, sql, (run_id, engine_id, limit))


def get_alerts(
    database_url: str,
    run_id: str,
    engine_id: int | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    if engine_id is None:
        sql = """
            SELECT id, run_id, engine_id, cycle, event_ts, alert_type, severity, message,
                   predicted_rul, health, anomaly_code, is_acknowledged
            FROM alerts
            WHERE run_id = %s
            ORDER BY event_ts DESC, id DESC
            LIMIT %s
        """
        params = (run_id, limit)
    else:
        sql = """
            SELECT id, run_id, engine_id, cycle, event_ts, alert_type, severity, message,
                   predicted_rul, health, anomaly_code, is_acknowledged
            FROM alerts
            WHERE run_id = %s
              AND engine_id = %s
            ORDER BY event_ts DESC, id DESC
            LIMIT %s
        """
        params = (run_id, engine_id, limit)
    return _fetch_all(database_url, sql, params)


def get_alert_type_counts(database_url: str, run_id: str) -> list[dict[str, Any]]:
    sql = """
        SELECT alert_type, COUNT(*) AS alert_count
        FROM alerts
        WHERE run_id = %s
        GROUP BY alert_type
        ORDER BY alert_type
    """
    return _fetch_all(database_url, sql, (run_id,))


def get_run_engine_overview(database_url: str, run_id: str) -> list[dict[str, Any]]:
    sql = """
        SELECT
            e.engine_id,
            t.latest_cycle,
            p.latest_predicted_rul,
            t.latest_health,
            COALESCE(a.alerts_count, 0) AS alerts_count,
            t.last_anomaly,
            COALESCE(a.has_critical_alert, FALSE) AS has_critical_alert,
            COALESCE(a.has_engine_failed, FALSE) AS has_engine_failed
        FROM engines e
        LEFT JOIN LATERAL (
            SELECT
                cycle AS latest_cycle,
                health AS latest_health,
                anomaly_code AS last_anomaly
            FROM telemetry_readings
            WHERE run_id = e.run_id
              AND engine_id = e.engine_id
            ORDER BY cycle DESC
            LIMIT 1
        ) t ON TRUE
        LEFT JOIN LATERAL (
            SELECT
                predicted_rul AS latest_predicted_rul
            FROM prediction_results
            WHERE run_id = e.run_id
              AND engine_id = e.engine_id
              AND is_window_ready = TRUE
            ORDER BY cycle DESC
            LIMIT 1
        ) p ON TRUE
        LEFT JOIN LATERAL (
            SELECT
                COUNT(*) AS alerts_count,
                BOOL_OR(severity = 'critical') AS has_critical_alert,
                BOOL_OR(alert_type = 'engine_failed') AS has_engine_failed
            FROM alerts
            WHERE run_id = e.run_id
              AND engine_id = e.engine_id
        ) a ON TRUE
        WHERE e.run_id = %s
        ORDER BY
            CASE
                WHEN COALESCE(a.has_critical_alert, FALSE) OR COALESCE(a.has_engine_failed, FALSE) THEN 0
                ELSE 1
            END,
            CASE
                WHEN p.latest_predicted_rul IS NULL THEN 1
                ELSE 0
            END,
            p.latest_predicted_rul ASC NULLS LAST,
            t.latest_health ASC NULLS LAST,
            e.engine_id ASC
    """
    return _fetch_all(database_url, sql, (run_id,))
