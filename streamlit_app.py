from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rul_iot.dashboard_queries import (
    get_alert_type_counts,
    get_alerts,
    get_engine_summary,
    get_predictions,
    get_run_engine_overview,
    get_run_summary,
    get_runs_table,
    get_telemetry,
    list_engines,
    list_runs,
)
from rul_iot.run_control import (
    create_control_file,
    find_control_file_for_run,
    read_control_state,
    request_action,
    update_control_state,
    wait_for_run_id,
)
from rul_iot.settings import AppSettings


LAST_LAUNCH_KEY = "dashboard_last_launch"
MANUAL_REFRESH_NONCE_KEY = "manual_refresh_nonce"
LAST_MANUAL_REFRESH_AT_KEY = "last_manual_refresh_at"
LAST_LIVE_REFRESH_AT_KEY = "last_live_refresh_at"
SELECTED_RUN_KEY = "selected_run_id"
SELECTED_ENGINE_KEY = "selected_engine_id"
PENDING_SELECTED_RUN_KEY = "pending_selected_run_id"
PENDING_SELECTED_ENGINE_KEY = "pending_selected_engine_id"
AUTO_REFRESH_INTERVAL_KEY = "auto_refresh_interval"
SENSOR_SELECTION_KEY = "sensor_selection"
SENSOR_MODE_KEY = "sensor_mode"
LAST_OBSERVED_RUN_KEY = "last_observed_run_id"
LAST_OBSERVED_RUN_STATUS_KEY = "last_observed_run_status"
LAST_OBSERVED_CONTROL_KEY = "last_observed_control_state"

MAX_RECENT_ROWS = 50
NORMALIZED_SENSOR_MODE = "Нормализованные значения"
RAW_SENSOR_MODE = "Исходные значения"

ALL_SENSORS = [
    "s2",
    "s3",
    "s4",
    "s6",
    "s7",
    "s8",
    "s9",
    "s11",
    "s12",
    "s13",
    "s14",
    "s15",
    "s17",
    "s20",
    "s21",
]
DEFAULT_SENSORS = ["s9", "s14", "s21"]

AUTO_REFRESH_OPTIONS = {
    "1 сек": 1,
    "2 сек": 2,
    "5 сек": 5,
}

RUN_STATUS_LABELS = {
    "running": "Выполняется",
    "finished": "Завершён",
    "failed": "Ошибка",
    "stopped": "Остановлен",
}

CONTROL_STATE_LABELS = {
    "starting": "Запуск",
    "running": "Выполняется",
    "paused": "На паузе",
    "stopping": "Останавливается",
    "stopped": "Остановлен",
    "finished": "Завершён",
    "failed": "Ошибка",
}

ALERT_TYPE_LABELS = {
    "window_not_ready": "Окно ещё не готово",
    "anomaly_detected": "Обнаружена аномалия",
    "low_rul": "Низкий прогноз RUL",
    "engine_failed": "Двигатель отказал",
}

SEVERITY_LABELS = {
    "info": "Инфо",
    "warning": "Предупреждение",
    "critical": "Критично",
}

SEVERITY_COLORS = {
    "info": "#1f77b4",
    "warning": "#ff7f0e",
    "critical": "#d62728",
}

ALERT_SYMBOLS = {
    "window_not_ready": "circle",
    "anomaly_detected": "diamond",
    "low_rul": "triangle-up",
    "engine_failed": "x",
}


@st.cache_data(ttl=10)
def load_runs(database_url: str, manual_refresh_nonce: int, limit: int = 100) -> list[dict[str, Any]]:
    del manual_refresh_nonce
    return list_runs(database_url, limit=limit)


@st.cache_data(ttl=10)
def load_runs_table(database_url: str, manual_refresh_nonce: int, limit: int = 100) -> list[dict[str, Any]]:
    del manual_refresh_nonce
    return get_runs_table(database_url, limit=limit)


@st.cache_data(ttl=10)
def load_engines(database_url: str, manual_refresh_nonce: int, run_id: str) -> list[dict[str, Any]]:
    del manual_refresh_nonce
    return list_engines(database_url, run_id=run_id)


@st.cache_data(ttl=10)
def load_run_summary(database_url: str, manual_refresh_nonce: int, run_id: str) -> dict[str, Any] | None:
    del manual_refresh_nonce
    return get_run_summary(database_url, run_id=run_id)


@st.cache_data(ttl=10)
def load_engine_summary(
    database_url: str,
    manual_refresh_nonce: int,
    run_id: str,
    engine_id: int,
) -> dict[str, Any] | None:
    del manual_refresh_nonce
    return get_engine_summary(database_url, run_id=run_id, engine_id=engine_id)


@st.cache_data(ttl=10)
def load_predictions(
    database_url: str,
    manual_refresh_nonce: int,
    run_id: str,
    engine_id: int,
    ready_only: bool = True,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    del manual_refresh_nonce
    return get_predictions(
        database_url,
        run_id=run_id,
        engine_id=engine_id,
        ready_only=ready_only,
        limit=limit,
    )


@st.cache_data(ttl=10)
def load_telemetry(
    database_url: str,
    manual_refresh_nonce: int,
    run_id: str,
    engine_id: int,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    del manual_refresh_nonce
    return get_telemetry(database_url, run_id=run_id, engine_id=engine_id, limit=limit)


@st.cache_data(ttl=10)
def load_alerts(
    database_url: str,
    manual_refresh_nonce: int,
    run_id: str,
    engine_id: int | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    del manual_refresh_nonce
    return get_alerts(database_url, run_id=run_id, engine_id=engine_id, limit=limit)


@st.cache_data(ttl=10)
def load_alert_type_counts(database_url: str, manual_refresh_nonce: int, run_id: str) -> list[dict[str, Any]]:
    del manual_refresh_nonce
    return get_alert_type_counts(database_url, run_id=run_id)


@st.cache_data(ttl=10)
def load_run_engine_overview(
    database_url: str,
    manual_refresh_nonce: int,
    run_id: str,
) -> list[dict[str, Any]]:
    del manual_refresh_nonce
    return get_run_engine_overview(database_url, run_id=run_id)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        LAST_LAUNCH_KEY: None,
        MANUAL_REFRESH_NONCE_KEY: 0,
        LAST_MANUAL_REFRESH_AT_KEY: datetime.now(),
        LAST_LIVE_REFRESH_AT_KEY: None,
        SELECTED_RUN_KEY: None,
        SELECTED_ENGINE_KEY: None,
        PENDING_SELECTED_RUN_KEY: None,
        PENDING_SELECTED_ENGINE_KEY: None,
        AUTO_REFRESH_INTERVAL_KEY: "2 сек",
        SENSOR_SELECTION_KEY: list(DEFAULT_SENSORS),
        SENSOR_MODE_KEY: NORMALIZED_SENSOR_MODE,
        LAST_OBSERVED_RUN_KEY: None,
        LAST_OBSERVED_RUN_STATUS_KEY: None,
        LAST_OBSERVED_CONTROL_KEY: None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _update_manual_refresh_state() -> None:
    st.cache_data.clear()
    st.session_state[MANUAL_REFRESH_NONCE_KEY] += 1
    st.session_state[LAST_MANUAL_REFRESH_AT_KEY] = datetime.now()


def _trigger_manual_refresh() -> None:
    _update_manual_refresh_state()
    st.rerun()


def _on_run_changed() -> None:
    _schedule_selection_update(run_id=st.session_state.get(SELECTED_RUN_KEY), engine_id=None)


def _schedule_selection_update(run_id: str | None = None, engine_id: int | None = None) -> None:
    st.session_state[PENDING_SELECTED_RUN_KEY] = run_id
    st.session_state[PENDING_SELECTED_ENGINE_KEY] = engine_id


def _apply_pending_selection_updates() -> None:
    pending_run_id = st.session_state.get(PENDING_SELECTED_RUN_KEY)
    pending_engine_id = st.session_state.get(PENDING_SELECTED_ENGINE_KEY)

    if pending_run_id is not None:
        st.session_state[SELECTED_RUN_KEY] = pending_run_id
        st.session_state[PENDING_SELECTED_RUN_KEY] = None

    if pending_engine_id is not None or pending_run_id is not None:
        st.session_state[SELECTED_ENGINE_KEY] = pending_engine_id
        st.session_state[PENDING_SELECTED_ENGINE_KEY] = None


def _resolve_python_executable(project_root: Path) -> str:
    candidates = [
        Path(sys.executable),
        project_root / ".venv" / "Scripts" / "python.exe",
        project_root / ".venv" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return "python"


def _build_run_command(
    project_root: Path,
    engines: int,
    max_cycles: int,
    tick_seconds: float,
    seed: int,
    control_file: Path,
) -> tuple[list[str], str]:
    python_executable = _resolve_python_executable(project_root)
    command = [
        python_executable,
        "scripts/run_pipeline.py",
        "--engines",
        str(engines),
        "--max-cycles",
        str(max_cycles),
        "--tick-seconds",
        str(tick_seconds),
        "--seed",
        str(seed),
        "--control-file",
        str(control_file),
    ]
    return command, subprocess.list2cmdline(command)


def _launch_demo_run(
    project_root: Path,
    engines: int,
    max_cycles: int,
    tick_seconds: float,
    seed: int,
) -> tuple[subprocess.Popen[Any], Path, str]:
    control_file = create_control_file(project_root, command="")
    command, display_command = _build_run_command(
        project_root=project_root,
        engines=engines,
        max_cycles=max_cycles,
        tick_seconds=tick_seconds,
        seed=seed,
        control_file=control_file,
    )
    update_control_state(control_file, command=display_command)
    process = subprocess.Popen(command, cwd=project_root, shell=False)
    update_control_state(control_file, pid=process.pid, command=display_command)
    return process, control_file, display_command


def _sync_pending_launched_run() -> bool:
    launch_info = st.session_state.get(LAST_LAUNCH_KEY)
    if not launch_info or launch_info.get("run_id"):
        return False

    control_state = read_control_state(launch_info.get("control_file"))
    if control_state is None or not control_state.get("run_id"):
        return False

    launch_info["run_id"] = str(control_state["run_id"])
    st.session_state[LAST_LAUNCH_KEY] = launch_info
    _schedule_selection_update(run_id=str(control_state["run_id"]), engine_id=None)
    _update_manual_refresh_state()
    return True


def _sync_run_selection(runs_rows: list[dict[str, Any]]) -> str | None:
    if not runs_rows:
        st.session_state[SELECTED_RUN_KEY] = None
        st.session_state[SELECTED_ENGINE_KEY] = None
        return None

    run_ids = [str(row["run_id"]) for row in runs_rows]
    current_run_id = st.session_state.get(SELECTED_RUN_KEY)
    if current_run_id not in run_ids:
        st.session_state[SELECTED_RUN_KEY] = run_ids[0]
        st.session_state[SELECTED_ENGINE_KEY] = None

    return st.session_state[SELECTED_RUN_KEY]


def _sync_engine_selection(engines_rows: list[dict[str, Any]]) -> int | None:
    if not engines_rows:
        st.session_state[SELECTED_ENGINE_KEY] = None
        return None

    engine_ids = [int(row["engine_id"]) for row in engines_rows]
    current_engine_id = st.session_state.get(SELECTED_ENGINE_KEY)
    if current_engine_id not in engine_ids:
        st.session_state[SELECTED_ENGINE_KEY] = engine_ids[0]
    return st.session_state[SELECTED_ENGINE_KEY]


def _load_control_state_for_run(project_root: Path, run_id: str | None) -> dict[str, Any] | None:
    if run_id is None:
        return None

    launch_info = st.session_state.get(LAST_LAUNCH_KEY)
    if launch_info is not None:
        control_state = read_control_state(launch_info.get("control_file"))
        if control_state is not None and str(control_state.get("run_id")) == run_id:
            return control_state

    control_file = find_control_file_for_run(project_root, run_id)
    return None if control_file is None else read_control_state(control_file)


def _safe_get_run_summary(database_url: str, run_id: str | None) -> dict[str, Any] | None:
    if run_id is None:
        return None
    try:
        return get_run_summary(database_url, run_id)
    except Exception:
        return None


def _to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _format_datetime(value: Any) -> str:
    if value is None:
        return "Нет данных"
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return str(value)


def _format_metric_number(value: Any, *, digits: int = 2, empty_label: str = "Нет данных") -> str:
    if value is None:
        return empty_label
    return f"{float(value):.{digits}f}"


def _translate_run_status(value: Any) -> str:
    return RUN_STATUS_LABELS.get(str(value), str(value))


def _translate_alert_type(value: Any) -> str:
    return ALERT_TYPE_LABELS.get(str(value), str(value))


def _translate_severity(value: Any) -> str:
    return SEVERITY_LABELS.get(str(value), str(value))


def _translate_control_state(control_state: dict[str, Any] | None) -> str:
    if control_state is None:
        return "Недоступно"

    state = str(control_state.get("state", "starting"))
    requested_action = str(control_state.get("requested_action", "none"))
    if requested_action == "pause" and state == "running":
        return "Запрашивается пауза"
    if requested_action == "resume" and state == "paused":
        return "Запрашивается продолжение"
    if requested_action == "stop" and state in {"running", "paused", "stopping"}:
        return "Запрашивается остановка"
    return CONTROL_STATE_LABELS.get(state, state)


def _control_state_signature(control_state: dict[str, Any] | None) -> str | None:
    if control_state is None:
        return None
    return "|".join(
        [
            str(control_state.get("run_id", "")),
            str(control_state.get("state", "")),
            str(control_state.get("requested_action", "")),
        ]
    )


def _is_run_paused(control_state: dict[str, Any] | None) -> bool:
    return control_state is not None and str(control_state.get("state")) == "paused"


def _is_auto_refresh_active(
    run_summary: dict[str, Any] | None,
    control_state: dict[str, Any] | None,
) -> bool:
    if run_summary is None or str(run_summary.get("status")) != "running":
        return False
    if control_state is None:
        return True
    return str(control_state.get("state", "running")) not in {"paused", "stopping", "stopped", "finished", "failed"}


def _short_run_id(run_id: str | None) -> str:
    return "Нет данных" if not run_id else str(run_id)[:8]


def _build_run_option_label(run_row: dict[str, Any]) -> str:
    started_at = _format_datetime(run_row.get("started_at"))
    status = _translate_run_status(run_row.get("status"))
    engine_count = run_row.get("engine_count", "?")
    run_id = str(run_row.get("run_id", ""))
    return f"{started_at} | {status} | {engine_count} дв. | {_short_run_id(run_id)}"


def _normalize_sensor_values(
    telemetry_rows: list[dict[str, Any]],
    selected_sensors: list[str],
    sensor_mode: str,
) -> pd.DataFrame:
    df = _to_dataframe(telemetry_rows).sort_values("cycle", ascending=True)
    if df.empty or sensor_mode != NORMALIZED_SENSOR_MODE:
        return df

    for sensor_name in selected_sensors:
        if sensor_name not in df.columns:
            continue
        series = pd.to_numeric(df[sensor_name], errors="coerce")
        min_value = series.min(skipna=True)
        max_value = series.max(skipna=True)
        if pd.isna(min_value) or pd.isna(max_value):
            df[sensor_name] = series
            continue
        if max_value == min_value:
            df[sensor_name] = series.apply(lambda value: 0.0 if pd.notna(value) else float("nan"))
            continue
        df[sensor_name] = (series - min_value) / (max_value - min_value)
    return df


def _sync_live_transition(selected_run_id: str, run_summary: dict[str, Any] | None, control_state: dict[str, Any] | None) -> None:
    current_run_status = None if run_summary is None else str(run_summary.get("status"))
    current_control = _control_state_signature(control_state)

    previous_run_id = st.session_state.get(LAST_OBSERVED_RUN_KEY)
    previous_run_status = st.session_state.get(LAST_OBSERVED_RUN_STATUS_KEY)
    previous_control = st.session_state.get(LAST_OBSERVED_CONTROL_KEY)

    st.session_state[LAST_OBSERVED_RUN_KEY] = selected_run_id
    st.session_state[LAST_OBSERVED_RUN_STATUS_KEY] = current_run_status
    st.session_state[LAST_OBSERVED_CONTROL_KEY] = current_control

    if previous_run_id != selected_run_id:
        return

    if previous_run_status not in {None, current_run_status} or previous_control not in {None, current_control}:
        st.rerun()


def _prepare_runs_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = _to_dataframe(rows)
    if df.empty:
        return df
    df["status"] = df["status"].map(_translate_run_status)
    df = df.sort_values("started_at", ascending=False)
    return df.rename(
        columns={
            "run_id": "run_id",
            "started_at": "Начало",
            "finished_at": "Завершение",
            "seed": "Seed",
            "engine_count": "Двигателей",
            "max_cycles": "Макс. циклов",
            "tick_seconds": "Задержка, сек",
            "status": "Статус",
            "notes": "Примечание",
        }
    )


def _prepare_engines_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = _to_dataframe(rows)
    if df.empty:
        return df
    df = df.sort_values("engine_id", ascending=True)
    return df.rename(
        columns={
            "id": "ID",
            "run_id": "run_id",
            "engine_id": "Двигатель",
            "created_at": "Создано",
            "base_degradation_rate": "Базовая деградация",
            "initial_health": "Начальное здоровье",
            "failure_threshold": "Порог отказа",
        }
    )


def _prepare_alerts_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = _to_dataframe(rows)
    if df.empty:
        return df
    df = df.sort_values(["event_ts", "id"], ascending=[False, False])
    df["alert_type"] = df["alert_type"].map(_translate_alert_type)
    df["severity"] = df["severity"].map(_translate_severity)
    df["anomaly_code"] = df["anomaly_code"].fillna("Нет аномалии")
    df["is_acknowledged"] = df["is_acknowledged"].map({True: "Да", False: "Нет"})
    df = df.rename(
        columns={
            "event_ts": "Время события",
            "cycle": "Цикл",
            "alert_type": "Тип события",
            "severity": "Критичность",
            "message": "Сообщение",
            "predicted_rul": "Прогноз RUL",
            "health": "Здоровье",
            "anomaly_code": "Код аномалии",
            "is_acknowledged": "Подтверждено",
        }
    )
    return df[
        [
            "Время события",
            "Цикл",
            "Тип события",
            "Критичность",
            "Сообщение",
            "Код аномалии",
            "Прогноз RUL",
            "Здоровье",
            "Подтверждено",
        ]
    ]


def _prepare_predictions_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = _to_dataframe(rows)
    if df.empty:
        return df
    df = df.sort_values(["cycle", "event_ts"], ascending=[False, False])
    df["is_window_ready"] = df["is_window_ready"].map({True: "Да", False: "Нет"})
    df = df.rename(
        columns={
            "cycle": "Цикл",
            "event_ts": "Время",
            "model_name": "Модель",
            "window_size": "Размер окна",
            "predicted_rul": "Прогноз RUL",
            "is_window_ready": "Окно готово",
            "telemetry_rows_used": "Строк телеметрии",
        }
    )
    return df[
        [
            "Цикл",
            "Время",
            "Прогноз RUL",
            "Окно готово",
            "Размер окна",
            "Строк телеметрии",
            "Модель",
        ]
    ]


def _prepare_telemetry_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = _to_dataframe(rows)
    if df.empty:
        return df
    df = df.sort_values(["cycle", "event_ts"], ascending=[False, False])
    df["anomaly_code"] = df["anomaly_code"].fillna("Нет аномалии")
    df = df.rename(
        columns={
            "cycle": "Цикл",
            "event_ts": "Время",
            "operating_mode": "Режим",
            "sim_true_rul": "Истинный RUL",
            "health": "Здоровье",
            "anomaly_code": "Код аномалии",
        }
    )
    base_columns = [
        "Цикл",
        "Время",
        "Режим",
        "Здоровье",
        "Истинный RUL",
        "Код аномалии",
        "os1",
        "os2",
        "os3",
    ]
    sensor_columns = [sensor for sensor in ALL_SENSORS if sensor in df.columns]
    return df[base_columns + sensor_columns]


def _prepare_engine_overview_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = _to_dataframe(rows)
    if df.empty:
        return df
    df["last_anomaly"] = df["last_anomaly"].fillna("Нет аномалии")
    df["latest_predicted_rul"] = df["latest_predicted_rul"].apply(
        lambda value: "Нет данных" if pd.isna(value) else f"{float(value):.2f}"
    )
    df["latest_health"] = df["latest_health"].apply(
        lambda value: "Нет данных" if pd.isna(value) else f"{float(value):.3f}"
    )
    df["has_critical_alert"] = df["has_critical_alert"].map({True: "Да", False: "Нет"})
    df["has_engine_failed"] = df["has_engine_failed"].map({True: "Да", False: "Нет"})
    return df.rename(
        columns={
            "engine_id": "Двигатель",
            "latest_cycle": "Последний цикл",
            "latest_predicted_rul": "Последний прогноз RUL",
            "latest_health": "Последнее здоровье",
            "alerts_count": "Alerts",
            "last_anomaly": "Последняя аномалия",
            "has_critical_alert": "Есть critical",
            "has_engine_failed": "Есть отказ",
        }
    )


def _render_demo_guide() -> None:
    with st.expander("Как использовать демо", expanded=False):
        st.markdown(
            """
Этот интерфейс показывает, как симулятор генерирует телеметрию по двигателям,
а модель прогнозирует остаточный ресурс и поднимает предупреждения.
            """
        )
        st.markdown(
            """
**Что означают основные поля**

- `run_id` — идентификатор конкретного запуска симуляции.
- `engine_id` — идентификатор конкретного двигателя внутри выбранного запуска.
- `predicted RUL` — оценка модели, сколько циклов осталось до отказа.
- `sim_true_rul` — эталон симулятора: сколько циклов реально осталось в сценарии.
- `health` — внутренний показатель состояния двигателя: чем ниже, тем сильнее деградация.
- `alerts` — важные события системы: аномалия, низкий ресурс, отказ и другие сигналы.
            """
        )
        st.markdown(
            """
**Как использовать демо**

1. Выберите `run_id` в боковой панели.
2. Выберите `engine_id`, чтобы открыть данные конкретного двигателя.
3. Сначала посмотрите на верхние KPI: статус запуска, текущий cycle, число alerts и последний прогноз RUL.
4. Затем откройте график `Прогноз RUL`, чтобы увидеть, как оценка модели меняется по мере накопления данных.
5. Сравните его с графиком `Здоровье и истинный RUL`, чтобы понять реальную деградацию двигателя в симуляторе.
6. Проверьте блок `Alerts`, чтобы увидеть аномалии, предупреждения о низком ресурсе и момент отказа.
7. Если нужна детализация, используйте график сенсоров и справочные таблицы с телеметрией, прогнозами и событиями.
            """
        )

        st.markdown(
            """
**Что показывают ключевые графики**

- `Прогноз RUL` — оценка модели, сколько циклов осталось до отказа.
- `Здоровье и истинный RUL` — внутренняя деградация симулятора и эталонное значение остаточного ресурса.
- `Сенсоры` — поток телеметрии, по которому модель строит прогноз.
- `Alerts` — важные события: аномалия, низкий ресурс, отказ.
            """
        )

        quick_demo_col, live_demo_col = st.columns(2)
        with quick_demo_col:
            st.markdown(
                """
**Быстрый demo**

- `engines = 1`
- `max_cycles = 120`
- `tick_seconds = 0`
- `seed = 42`
                """
            )
        with live_demo_col:
            st.markdown(
                """
**Почти онлайн demo**

- `engines = 1`
- `max_cycles = 120`
- `tick_seconds = 1`
- `seed = 42`
- выбрать интервал обновления `1 сек`
                """
            )
        st.markdown(
            """
**Что означают параметры запуска**

- `Количество двигателей` — сколько двигателей симулируется одновременно.
- `Максимум циклов` — сколько максимум шагов пройдет симуляция.
- `Задержка между тиками` — пауза между циклами.
- `Seed` — зерно случайности для воспроизводимого сценария.
            """
        )


def _render_launch_status() -> None:
    launch_info = st.session_state.get(LAST_LAUNCH_KEY)
    st.markdown("### Последний запуск")
    if not launch_info:
        st.info("Demo-run ещё не запускался из интерфейса.")
        return

    if launch_info.get("run_id"):
        st.write(f"run_id: `{launch_info['run_id']}`")
    st.write(f"Время запуска: {launch_info['launched_at']}")
    st.write(f"PID процесса: {launch_info['pid']}")
    st.write(f"Команда: `{launch_info['display_command']}`")


def _render_refresh_status_sidebar(run_summary: dict[str, Any] | None, control_state: dict[str, Any] | None) -> None:
    st.markdown("### Обновление")
    st.write(f"Интервал: {st.session_state[AUTO_REFRESH_INTERVAL_KEY]}")
    st.write(f"Автообновление: {'Активно' if _is_auto_refresh_active(run_summary, control_state) else 'Остановлено'}")
    st.write(f"Статус запуска: {_translate_run_status(run_summary.get('status')) if run_summary is not None else 'Нет данных'}")
    st.write(f"Состояние управления: {_translate_control_state(control_state)}")
    st.caption(f"Последнее ручное обновление: {_format_datetime(st.session_state[LAST_MANUAL_REFRESH_AT_KEY])}")
    st.caption(f"Последнее auto-обновление: {_format_datetime(st.session_state[LAST_LIVE_REFRESH_AT_KEY])}")


def _render_run_control_sidebar(selected_run_id: str | None, control_state: dict[str, Any] | None) -> None:
    st.markdown("### Управление текущим run")
    st.write(f"Состояние управления: {_translate_control_state(control_state)}")
    if selected_run_id is None:
        st.caption("Выберите запуск, чтобы увидеть доступные действия.")
    else:
        st.caption(f"Выбранный run: `{_short_run_id(selected_run_id)}`")

    if selected_run_id is None or control_state is None or str(control_state.get("run_id")) != selected_run_id:
        st.caption("Локальное управление доступно для demo-run, запущенного из этого интерфейса.")
        pause_enabled = False
        resume_enabled = False
        stop_enabled = False
        control_file = None
        state = ""
        requested_action = ""
    else:
        control_file = control_state.get("control_file")
        state = str(control_state.get("state", "starting"))
        requested_action = str(control_state.get("requested_action", "none"))
        pause_enabled = state == "running" and requested_action == "none"
        resume_enabled = state == "paused" and requested_action != "stop"
        stop_enabled = state in {"starting", "running", "paused"} and requested_action != "stop"

    pause_col, resume_col, stop_col = st.columns(3)
    if pause_col.button("⏸", help="Пауза", use_container_width=True, disabled=not pause_enabled):
        request_action(control_file, "pause")
        st.rerun()
    pause_col.caption("Пауза")
    if resume_col.button("▶", help="Продолжить", use_container_width=True, disabled=not resume_enabled):
        request_action(control_file, "resume")
        st.rerun()
    resume_col.caption("Продолжить")
    if stop_col.button("⏹", help="Завершить", use_container_width=True, disabled=not stop_enabled):
        request_action(control_file, "stop")
        st.rerun()
    stop_col.caption("Завершить")


def _render_kpis(
    run_summary: dict[str, Any],
    engine_summary: dict[str, Any] | None,
    selected_run_id: str,
    selected_engine_id: int | None,
    refreshed_at_label: str,
) -> None:
    st.caption(f"Последнее обновление данных: {refreshed_at_label}")

    first_row = st.columns(5)
    first_row[0].metric("Короткий run_id", _short_run_id(selected_run_id))
    first_row[1].metric("ID двигателя", "Нет данных" if selected_engine_id is None else str(selected_engine_id))
    first_row[2].metric("Статус запуска", _translate_run_status(run_summary.get("status")))
    first_row[3].metric(
        "Текущий cycle",
        "Нет данных" if engine_summary is None or engine_summary.get("latest_cycle") is None else str(engine_summary["latest_cycle"]),
    )
    first_row[4].metric(
        "Количество alerts",
        str(run_summary.get("alert_count", 0) if engine_summary is None else engine_summary.get("alert_count", 0)),
    )

    second_row = st.columns(5)
    second_row[0].metric(
        "Последний прогноз RUL",
        "Нет данных"
        if engine_summary is None or engine_summary.get("latest_predicted_rul") is None
        else _format_metric_number(engine_summary.get("latest_predicted_rul"), digits=2),
    )
    second_row[1].metric(
        "Последний истинный RUL",
        "Нет данных"
        if engine_summary is None or engine_summary.get("latest_true_rul") is None
        else _format_metric_number(engine_summary.get("latest_true_rul"), digits=2),
    )
    second_row[2].metric(
        "Последнее здоровье",
        "Нет данных" if engine_summary is None else _format_metric_number(engine_summary.get("latest_health"), digits=3),
    )
    second_row[3].metric(
        "Последний режим",
        "Нет данных"
        if engine_summary is None or engine_summary.get("latest_operating_mode") is None
        else str(engine_summary.get("latest_operating_mode")),
    )
    second_row[4].metric(
        "Последняя аномалия",
        "Нет данных"
        if engine_summary is None
        else ("Нет аномалии" if engine_summary.get("latest_anomaly_code") is None else str(engine_summary.get("latest_anomaly_code"))),
    )

    st.caption(f"Полный run_id: {selected_run_id}")


def _build_interpretation(
    run_summary: dict[str, Any],
    engine_summary: dict[str, Any] | None,
    alerts_rows: list[dict[str, Any]],
) -> tuple[str, str]:
    if engine_summary is None:
        return ("info", "Для выбранного запуска пока нет данных по двигателю.")

    has_critical_alert = any(str(row.get("severity")) == "critical" for row in alerts_rows)
    engine_failed_row = next((row for row in alerts_rows if str(row.get("alert_type")) == "engine_failed"), None)
    latest_anomaly = engine_summary.get("latest_anomaly_code")
    latest_predicted_rul = engine_summary.get("latest_predicted_rul")
    latest_health = engine_summary.get("latest_health")
    failure_threshold = engine_summary.get("failure_threshold")
    run_status = str(run_summary.get("status"))

    if engine_failed_row is not None or (
        latest_health is not None
        and failure_threshold is not None
        and float(latest_health) <= float(failure_threshold)
    ):
        cycle = engine_failed_row.get("cycle") if engine_failed_row is not None else engine_summary.get("latest_cycle")
        return ("error", f"Двигатель достиг порога отказа. Последний зафиксированный цикл: {cycle}.")
    if has_critical_alert:
        return ("error", "По выбранному двигателю есть критические события. Требуется немедленное внимание.")
    if latest_anomaly is not None:
        return ("warning", f"Зафиксирована аномалия: {latest_anomaly}. Состояние двигателя требует внимания.")
    if latest_predicted_rul is not None and float(latest_predicted_rul) < 25:
        return ("warning", f"Прогнозируемый RUL снижается: {float(latest_predicted_rul):.2f}. Ресурс близок к исчерпанию.")
    if latest_health is not None and float(latest_health) < 0.75:
        return ("warning", f"Наблюдается деградация двигателя: health = {float(latest_health):.3f}.")
    if run_status == "finished":
        return ("info", "Запуск завершён. Критических отклонений по выбранному двигателю не обнаружено.")
    return ("success", "Двигатель работает в штатном режиме.")


def _render_interpretation(
    run_summary: dict[str, Any],
    engine_summary: dict[str, Any] | None,
    alerts_rows: list[dict[str, Any]],
) -> None:
    st.subheader("Ключевая интерпретация")
    level, message = _build_interpretation(run_summary, engine_summary, alerts_rows)
    if level == "error":
        st.error(message)
    elif level == "warning":
        st.warning(message)
    elif level == "success":
        st.success(message)
    else:
        st.info(message)


def _render_predictions_chart(predictions_ready: list[dict[str, Any]]) -> None:
    st.subheader("Прогноз RUL")
    st.caption("На графике отображаются только прогнозы с готовым окном.")
    if not predictions_ready:
        st.info("Для выбранного двигателя пока нет прогнозов с готовым окном.")
        return

    df = _to_dataframe(predictions_ready).sort_values("cycle", ascending=True)
    fig = px.line(df, x="cycle", y="predicted_rul", markers=True, labels={"cycle": "Цикл", "predicted_rul": "Прогноз RUL"})
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20), xaxis_title="Цикл", yaxis_title="Прогноз RUL")
    st.plotly_chart(fig, use_container_width=True)


def _render_telemetry_chart(telemetry_rows: list[dict[str, Any]]) -> None:
    st.subheader("Здоровье и истинный RUL")
    if not telemetry_rows:
        st.info("Для выбранного двигателя пока нет телеметрии.")
        return

    df = _to_dataframe(telemetry_rows).sort_values("cycle", ascending=True)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df["cycle"], y=df["health"], mode="lines+markers", name="Здоровье"), secondary_y=False)
    if df["sim_true_rul"].notna().any():
        fig.add_trace(go.Scatter(x=df["cycle"], y=df["sim_true_rul"], mode="lines+markers", name="Истинный RUL"), secondary_y=True)
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20))
    fig.update_xaxes(title_text="Цикл")
    fig.update_yaxes(title_text="Здоровье", secondary_y=False)
    fig.update_yaxes(title_text="Истинный RUL", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)


def _render_alert_type_chart(alert_type_counts: list[dict[str, Any]]) -> None:
    if not alert_type_counts:
        st.info("Для выбранного запуска пока нет событий и предупреждений.")
        return

    df = _to_dataframe(alert_type_counts)
    df["alert_type_label"] = df["alert_type"].map(_translate_alert_type)
    fig = px.bar(df, x="alert_type_label", y="alert_count", labels={"alert_type_label": "Тип события", "alert_count": "Количество"})
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20), xaxis_title="Тип события", yaxis_title="Количество")
    st.plotly_chart(fig, use_container_width=True)


def _render_alert_timeline(alert_rows: list[dict[str, Any]]) -> None:
    if not alert_rows:
        st.info("Для выбранного двигателя пока нет alert-событий.")
        return

    df = _to_dataframe(alert_rows).sort_values(["event_ts", "cycle"], ascending=[True, True])
    fig = go.Figure()
    for severity in ("info", "warning", "critical"):
        for alert_type in ALERT_TYPE_LABELS:
            subset = df[(df["severity"] == severity) & (df["alert_type"] == alert_type)]
            if subset.empty:
                continue
            marker_size = 18 if alert_type == "engine_failed" else (13 if severity == "critical" else 11)
            customdata = subset.apply(
                lambda row: [
                    _translate_alert_type(row["alert_type"]),
                    _translate_severity(row["severity"]),
                    row["message"],
                    "Нет аномалии" if row["anomaly_code"] is None else row["anomaly_code"],
                    "Нет данных" if row["predicted_rul"] is None else f"{float(row['predicted_rul']):.2f}",
                    "Нет данных" if row["health"] is None else f"{float(row['health']):.3f}",
                ],
                axis=1,
                result_type="expand",
            )
            fig.add_trace(
                go.Scatter(
                    x=subset["event_ts"],
                    y=subset["cycle"],
                    mode="markers",
                    name=f"{_translate_severity(severity)}: {_translate_alert_type(alert_type)}",
                    marker=dict(color=SEVERITY_COLORS[severity], symbol=ALERT_SYMBOLS[alert_type], size=marker_size, line=dict(width=1, color="#1f1f1f")),
                    customdata=customdata,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Время события: %{x|%Y-%m-%d %H:%M:%S}<br>"
                        "Цикл: %{y}<br>"
                        "Критичность: %{customdata[1]}<br>"
                        "Сообщение: %{customdata[2]}<br>"
                        "Код аномалии: %{customdata[3]}<br>"
                        "Прогноз RUL: %{customdata[4]}<br>"
                        "Здоровье: %{customdata[5]}<extra></extra>"
                    ),
                )
            )
    fig.update_layout(
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis_title="Время события",
        yaxis_title="Цикл",
        legend_title_text="Критичность и тип события",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_alerts_section(alert_type_counts: list[dict[str, Any]], alerts_rows: list[dict[str, Any]]) -> None:
    st.subheader("Alerts")
    st.caption("Alerts показывают ключевые события: начало аномалии, низкий прогноз ресурса и отказ двигателя.")

    has_critical_alert = any(str(row.get("severity")) == "critical" for row in alerts_rows)
    engine_failed_row = next((row for row in alerts_rows if str(row.get("alert_type")) == "engine_failed"), None)

    if has_critical_alert:
        st.error("Есть критические события по выбранному двигателю.")
    if engine_failed_row is not None:
        st.error(f"Двигатель достиг порога отказа на цикле {engine_failed_row.get('cycle')}.")

    left_column, right_column = st.columns([1, 2])
    with left_column:
        _render_alert_type_chart(alert_type_counts)
    with right_column:
        _render_alert_timeline(alerts_rows)


def _render_sensor_chart(telemetry_rows: list[dict[str, Any]], selected_sensors: list[str], sensor_mode: str) -> None:
    st.subheader("Сенсоры")
    st.caption("График показывает поток телеметрии, на основе которой модель строит прогноз.")
    sensor_mode_options = [NORMALIZED_SENSOR_MODE, RAW_SENSOR_MODE]
    if hasattr(st, "segmented_control"):
        st.segmented_control(
            "Режим отображения",
            options=sensor_mode_options,
            key=SENSOR_MODE_KEY,
        )
    else:
        st.radio(
            "Режим отображения",
            options=sensor_mode_options,
            key=SENSOR_MODE_KEY,
            horizontal=True,
        )

    st.multiselect(
        "Сенсоры для графика",
        options=ALL_SENSORS,
        key=SENSOR_SELECTION_KEY,
        help="На графике ниже отображаются только выбранные сенсоры.",
    )
    selected_sensors = st.session_state[SENSOR_SELECTION_KEY]
    sensor_mode = st.session_state[SENSOR_MODE_KEY]

    if sensor_mode == NORMALIZED_SENSOR_MODE:
        st.caption("Нормализация применяется только для визуализации.")
    if len(selected_sensors) > 6:
        st.warning("Слишком много сенсоров на одном графике ухудшают читаемость.")
    if not telemetry_rows:
        st.info("Для выбранного двигателя пока нет телеметрии для графика сенсоров.")
        return
    if not selected_sensors:
        st.info("Выберите хотя бы один сенсор для отображения графика.")
        return

    df = _normalize_sensor_values(telemetry_rows, selected_sensors, sensor_mode)
    fig = go.Figure()
    for sensor_name in selected_sensors:
        if sensor_name not in df.columns:
            continue
        fig.add_trace(go.Scatter(x=df["cycle"], y=df[sensor_name], mode="lines", name=sensor_name))

    if not fig.data:
        st.info("Для выбранных сенсоров пока нет данных.")
        return

    y_axis_title = "Нормализованное значение (0–1)" if sensor_mode == NORMALIZED_SENSOR_MODE else "Значение сенсора"
    fig.update_layout(
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis_title="Цикл",
        yaxis_title=y_axis_title,
        legend_title_text="Сенсоры",
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_engine_comparison(engine_overview_rows: list[dict[str, Any]]) -> None:
    st.subheader("Сравнение двигателей в выбранном запуске")
    if not engine_overview_rows:
        st.info("Для выбранного запуска пока нет данных для сравнения двигателей.")
        return

    overview_df = _to_dataframe(engine_overview_rows)
    display_df = _prepare_engine_overview_df(engine_overview_rows)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    chart_df = overview_df.copy()
    chart_df["is_problem"] = chart_df["has_critical_alert"] | chart_df["has_engine_failed"]
    if chart_df["latest_predicted_rul"].notna().any():
        chart_title = "Последний прогноз RUL по двигателям"
        y_column = "latest_predicted_rul"
        y_label = "Последний прогноз RUL"
    else:
        chart_title = "Последнее здоровье по двигателям"
        y_column = "latest_health"
        y_label = "Последнее здоровье"

    chart_df = chart_df[chart_df[y_column].notna()].copy()
    if chart_df.empty:
        st.info("Для выбранного запуска пока нет данных для сравнительного графика.")
        return

    chart_df["engine_label"] = chart_df["engine_id"].apply(lambda value: f"Двигатель {value}")
    fig = px.bar(
        chart_df,
        x="engine_label",
        y=y_column,
        color="is_problem",
        color_discrete_map={True: "#d62728", False: "#1f77b4"},
        labels={"engine_label": "Двигатель", y_column: y_label, "is_problem": "Проблемный двигатель"},
        title=chart_title,
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis_title="Двигатель",
        yaxis_title=y_label,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_recent_tables(
    predictions_rows: list[dict[str, Any]],
    telemetry_rows: list[dict[str, Any]],
    alerts_rows: list[dict[str, Any]],
) -> None:
    st.subheader("Последние записи по выбранному двигателю")
    st.caption("В таблицах наверху показаны самые свежие данные.")

    tab_predictions, tab_telemetry, tab_alerts = st.tabs(
        ["Последние прогнозы", "Последняя телеметрия", "Последние оповещения"]
    )

    with tab_predictions:
        predictions_df = _prepare_predictions_df(predictions_rows)
        if predictions_df.empty:
            st.info("Для выбранного двигателя пока нет прогнозов.")
        else:
            st.dataframe(predictions_df, use_container_width=True, hide_index=True)

    with tab_telemetry:
        telemetry_df = _prepare_telemetry_df(telemetry_rows)
        if telemetry_df.empty:
            st.info("Для выбранного двигателя пока нет телеметрии.")
        else:
            st.dataframe(telemetry_df, use_container_width=True, hide_index=True)

    with tab_alerts:
        alerts_df = _prepare_alerts_df(alerts_rows)
        if alerts_df.empty:
            st.info("Для выбранного двигателя пока нет alert-событий.")
        else:
            st.dataframe(alerts_df, use_container_width=True, hide_index=True)


def _render_reference_tables(runs_rows: list[dict[str, Any]], engines_rows: list[dict[str, Any]]) -> None:
    with st.expander("Справочные таблицы", expanded=False):
        tab_runs, tab_engines = st.tabs(["Запуски", "Двигатели"])

        with tab_runs:
            runs_df = _prepare_runs_df(runs_rows)
            if runs_df.empty:
                st.info("В базе пока нет запусков.")
            else:
                st.dataframe(runs_df, use_container_width=True, hide_index=True)

        with tab_engines:
            engines_df = _prepare_engines_df(engines_rows)
            if engines_df.empty:
                st.info("Для выбранного запуска пока нет данных по двигателям.")
            else:
                st.dataframe(engines_df, use_container_width=True, hide_index=True)


def _fetch_live_snapshot(database_url: str, project_root: Path, run_id: str, engine_id: int | None) -> dict[str, Any]:
    control_state = _load_control_state_for_run(project_root, run_id)
    snapshot: dict[str, Any] = {
        "run_summary": get_run_summary(database_url, run_id),
        "control_state": control_state,
        "engine_summary": None,
        "predictions_ready_rows": [],
        "telemetry_rows": [],
        "alerts_rows": [],
        "alert_type_rows": get_alert_type_counts(database_url, run_id),
        "engine_overview_rows": get_run_engine_overview(database_url, run_id),
    }

    if engine_id is not None:
        snapshot["engine_summary"] = get_engine_summary(database_url, run_id, engine_id)
        snapshot["predictions_ready_rows"] = get_predictions(database_url, run_id, engine_id, ready_only=True, limit=1000)
        snapshot["telemetry_rows"] = get_telemetry(database_url, run_id, engine_id, limit=1000)
        snapshot["alerts_rows"] = get_alerts(database_url, run_id, engine_id, limit=300)

    return snapshot


def _render_live_footer(
    run_summary: dict[str, Any],
    control_state: dict[str, Any] | None,
    selected_run_id: str,
    selected_engine_id: int | None,
) -> None:
    auto_label = "активно" if _is_auto_refresh_active(run_summary, control_state) else "остановлено"
    interval_label = st.session_state[AUTO_REFRESH_INTERVAL_KEY]
    refreshed_at = _format_datetime(st.session_state[LAST_LIVE_REFRESH_AT_KEY])
    engine_label = "Нет данных" if selected_engine_id is None else str(selected_engine_id)
    st.caption(
        f"Последнее обновление: {refreshed_at} | Автообновление: {auto_label} | "
        f"Интервал: {interval_label} | run: {_short_run_id(selected_run_id)} | engine: {engine_label}"
    )


def _render_monitoring_fragment(settings: AppSettings, run_summary: dict[str, Any] | None, control_state: dict[str, Any] | None) -> None:
    run_every = AUTO_REFRESH_OPTIONS[st.session_state[AUTO_REFRESH_INTERVAL_KEY]] if _is_auto_refresh_active(run_summary, control_state) else None

    @st.fragment(run_every=run_every)
    def _monitoring_fragment() -> None:
        selected_run_id = st.session_state.get(SELECTED_RUN_KEY)
        selected_engine_id = st.session_state.get(SELECTED_ENGINE_KEY)
        if selected_run_id is None:
            st.info("Выберите запуск в боковой панели.")
            return

        try:
            snapshot = _fetch_live_snapshot(settings.database_url, settings.project_root, selected_run_id, selected_engine_id)
        except Exception as exc:
            st.error("Не удалось обновить мониторинговые данные.")
            st.code(str(exc))
            return

        st.session_state[LAST_LIVE_REFRESH_AT_KEY] = datetime.now()
        current_run_summary = snapshot["run_summary"]
        current_control_state = snapshot["control_state"]
        if current_run_summary is None:
            st.warning("Выбранный запуск не найден в базе данных.")
            return

        _sync_live_transition(selected_run_id, current_run_summary, current_control_state)

        if _is_run_paused(current_control_state):
            st.warning("Demo-run на паузе")

        _render_kpis(
            current_run_summary,
            snapshot["engine_summary"],
            selected_run_id,
            selected_engine_id,
            _format_datetime(st.session_state[LAST_LIVE_REFRESH_AT_KEY]),
        )
        _render_interpretation(current_run_summary, snapshot["engine_summary"], snapshot["alerts_rows"])

        charts_left, charts_right = st.columns(2)
        with charts_left:
            _render_predictions_chart(snapshot["predictions_ready_rows"])
        with charts_right:
            _render_telemetry_chart(snapshot["telemetry_rows"])

        _render_alerts_section(snapshot["alert_type_rows"], snapshot["alerts_rows"])
        _render_sensor_chart(
            snapshot["telemetry_rows"],
            st.session_state[SENSOR_SELECTION_KEY],
            st.session_state[SENSOR_MODE_KEY],
        )
        _render_engine_comparison(snapshot["engine_overview_rows"])
        _render_live_footer(current_run_summary, current_control_state, selected_run_id, selected_engine_id)

    _monitoring_fragment()


def main() -> None:
    st.set_page_config(page_title="Демонстрационная панель мониторинга", layout="wide")
    _init_session_state()
    settings = AppSettings.from_env()
    _apply_pending_selection_updates()

    if _sync_pending_launched_run():
        st.rerun()

    manual_refresh_nonce = int(st.session_state[MANUAL_REFRESH_NONCE_KEY])
    runs_error: str | None = None
    try:
        runs_rows = load_runs(settings.database_url, manual_refresh_nonce)
    except Exception as exc:
        runs_rows = []
        runs_error = str(exc)

    if runs_error is None:
        _sync_run_selection(runs_rows)

    selected_run_id: str | None = st.session_state.get(SELECTED_RUN_KEY)
    engines_rows: list[dict[str, Any]] = []
    if selected_run_id is not None:
        try:
            engines_rows = load_engines(settings.database_url, manual_refresh_nonce, selected_run_id)
        except Exception:
            engines_rows = []
        _sync_engine_selection(engines_rows)

    selected_engine_id: int | None = st.session_state.get(SELECTED_ENGINE_KEY)
    current_run_summary = _safe_get_run_summary(settings.database_url, selected_run_id)
    current_control_state = _load_control_state_for_run(settings.project_root, selected_run_id)

    st.title("Локальная демонстрационная панель мониторинга")
    st.caption("Интерфейс читает данные из PostgreSQL, автоматически обновляется для активного run и позволяет управлять локальным demo-run.")
    _render_demo_guide()

    with st.sidebar:
        st.header("Панель управления")
        st.radio("Интервал обновления", options=list(AUTO_REFRESH_OPTIONS.keys()), key=AUTO_REFRESH_INTERVAL_KEY)
        if st.button("Обновить вручную", type="secondary", use_container_width=True):
            _trigger_manual_refresh()

        _render_refresh_status_sidebar(current_run_summary, current_control_state)

        st.markdown("### Выбор данных")
        if runs_error is not None:
            st.error("Не удалось получить данные из PostgreSQL.")
            st.caption(runs_error)
        elif not runs_rows:
            st.info("В базе пока нет запусков. Сначала запустите demo-run.")
        else:
            run_options = [str(row["run_id"]) for row in runs_rows]
            run_labels = {str(row["run_id"]): _build_run_option_label(row) for row in runs_rows}
            st.selectbox(
                "Запуск (run_id)",
                options=run_options,
                key=SELECTED_RUN_KEY,
                format_func=lambda run_id: run_labels[run_id],
                on_change=_on_run_changed,
            )
            selected_run_id = st.session_state.get(SELECTED_RUN_KEY)
            if engines_rows:
                st.selectbox(
                    "Двигатель (engine_id)",
                    options=[int(row["engine_id"]) for row in engines_rows],
                    key=SELECTED_ENGINE_KEY,
                    format_func=lambda engine_id: f"Двигатель {engine_id}",
                )
            else:
                st.info("Для выбранного запуска пока нет данных по двигателям.")

        _render_run_control_sidebar(selected_run_id, current_control_state)

        st.markdown("### Новый demo-run")
        with st.form("demo_run_form"):
            engines_value = st.number_input("Количество двигателей", min_value=1, value=int(settings.sim_engine_count), step=1)
            max_cycles_value = st.number_input("Максимум циклов", min_value=1, value=int(settings.sim_max_cycles), step=10)
            tick_seconds_value = st.number_input(
                "Задержка между тиками (сек)",
                min_value=0.0,
                value=float(settings.sim_tick_seconds),
                step=0.1,
                format="%.2f",
            )
            seed_value = st.number_input("Seed", value=int(settings.sim_random_seed), step=1)
            submitted = st.form_submit_button("Запустить demo-run", use_container_width=True)

        if submitted:
            try:
                process, control_file, display_command = _launch_demo_run(
                    project_root=settings.project_root,
                    engines=int(engines_value),
                    max_cycles=int(max_cycles_value),
                    tick_seconds=float(tick_seconds_value),
                    seed=int(seed_value),
                )
                launched_run_id = wait_for_run_id(control_file, timeout_seconds=3.0, poll_interval=0.1)
                st.session_state[LAST_LAUNCH_KEY] = {
                    "pid": process.pid,
                    "control_file": str(control_file),
                    "display_command": display_command,
                    "launched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "run_id": launched_run_id,
                }
                if launched_run_id is not None:
                    _schedule_selection_update(run_id=launched_run_id, engine_id=None)
                _update_manual_refresh_state()
                st.rerun()
            except Exception as exc:
                st.error(f"Не удалось запустить demo-run: {exc}")

        _render_launch_status()

    if runs_error is not None:
        st.error("Не удалось получить данные из PostgreSQL.")
        st.code(runs_error)
        return

    if not runs_rows:
        st.info("В базе пока нет запусков. Сначала запустите demo-run из боковой панели.")
        return

    selected_run_id = st.session_state.get(SELECTED_RUN_KEY)
    selected_engine_id = st.session_state.get(SELECTED_ENGINE_KEY)
    if selected_run_id is None:
        st.info("Выберите запуск в боковой панели.")
        return

    current_run_summary = _safe_get_run_summary(settings.database_url, selected_run_id)
    current_control_state = _load_control_state_for_run(settings.project_root, selected_run_id)
    _render_monitoring_fragment(settings, current_run_summary, current_control_state)

    try:
        runs_table_rows = load_runs_table(settings.database_url, manual_refresh_nonce)
        predictions_table_rows = []
        telemetry_table_rows = []
        alerts_table_rows = []
        if selected_engine_id is not None:
            predictions_table_rows = load_predictions(
                settings.database_url,
                manual_refresh_nonce,
                selected_run_id,
                selected_engine_id,
                ready_only=False,
                limit=MAX_RECENT_ROWS,
            )
            telemetry_table_rows = load_telemetry(
                settings.database_url,
                manual_refresh_nonce,
                selected_run_id,
                selected_engine_id,
                limit=MAX_RECENT_ROWS,
            )
            alerts_table_rows = load_alerts(
                settings.database_url,
                manual_refresh_nonce,
                selected_run_id,
                selected_engine_id,
                limit=MAX_RECENT_ROWS,
            )
    except Exception as exc:
        st.error("Не удалось получить данные для таблиц.")
        st.code(str(exc))
        return

    _render_recent_tables(
        predictions_rows=predictions_table_rows,
        telemetry_rows=telemetry_table_rows,
        alerts_rows=alerts_table_rows,
    )
    _render_reference_tables(runs_rows=runs_table_rows, engines_rows=engines_rows)


if __name__ == "__main__":
    main()
