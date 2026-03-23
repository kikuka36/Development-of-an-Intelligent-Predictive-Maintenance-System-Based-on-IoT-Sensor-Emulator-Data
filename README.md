# Local IoT RUL Prototype

Локальный прототип курсового проекта для online-прогнозирования `RUL` оборудования.

Основной pipeline:
- генерирует новую синтетическую телеметрию через state-based simulator;
- пишет телеметрию в PostgreSQL;
- читает последние `50` наблюдений по двигателю;
- строит признаки строго по `research/artifacts_rul_model/config.json`;
- выполняет прогноз через `research/artifacts_rul_model/rul_model.joblib`;
- сохраняет результат в `prediction_results`.

В рабочем коде используется только `HistGB`. LSTM-артефакты остаются в `research/artifacts_rul_model/` только как исследовательские.

## Project Layout 

```text
src/rul_iot/
  settings.py
  types.py
  model.py
  features.py
  simulator.py
  db.py
  pipeline.py
scripts/
  init_db.py
  run_pipeline.py
  smoke_check.py
sql/
  schema.sql
research/artifacts_rul_model/
  config.json
  rul_model.joblib
```

## Requirements

- Python `3.11+`
- локальный PostgreSQL
- доступ к существующим артефактам в `research/artifacts_rul_model/`

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Отредактируйте `.env` и укажите ваш `DATABASE_URL`, если он отличается от примера.

Пример создания базы данных:

```powershell
createdb rul_iot
```

Если `createdb` недоступен в `PATH`, можно создать базу через `psql`:

```powershell
psql -U postgres -c "CREATE DATABASE rul_iot;"
```

## Initialize Schema

```powershell
python scripts/init_db.py
```

## Run Smoke Check

Smoke-check не требует PostgreSQL и проверяет:
- совпадение online feature engineering с `config.json`;
- успешный прогноз через `HistGB` на синтетическом окне.

```powershell
python scripts/smoke_check.py
```

## Run The Full Pipeline

Быстрый локальный прогон:

```powershell
python scripts/run_pipeline.py --engines 2 --max-cycles 60 --tick-seconds 0 --seed 42
```

Более длительный demo-запуск:

```powershell
python scripts/run_pipeline.py --engines 5 --max-cycles 180 --tick-seconds 0.2 --seed 42
```

Что делает pipeline:
- генерирует synthetic telemetry для каждого двигателя;
- сохраняет `os1/os2/os3`, 15 сенсоров и debug-поля `sim_true_rul`, `health`, `anomaly_code`;
- после накопления окна `50` строит `90` признаков;
- предсказывает `RUL` через `HistGB`;
- сохраняет прогноз в `prediction_results`.

## Useful SQL Checks

Количество записей телеметрии:

```sql
SELECT COUNT(*) FROM telemetry_readings;
```

Последние прогнозы:

```sql
SELECT engine_id, cycle, predicted_rul, is_window_ready
FROM prediction_results
ORDER BY id DESC
LIMIT 20;
```

Проверка, что после прогрева окна появились валидные прогнозы:

```sql
SELECT COUNT(*)
FROM prediction_results
WHERE is_window_ready = TRUE;
```

## Notes

- `sim_true_rul`, `health`, `anomaly_code` сохраняются только как сервисные поля и не участвуют в feature engineering.
- Для online inference используются только сенсоры из `config["sensors"]`.
- Порядок признаков жёстко сверяется с `config["feature_names"]`.
- Scaler не используется, потому что финальный артефакт `HistGB` обучен без scaler.

## Database Schema Updates

- `runs` stores pipeline run metadata: start and finish timestamps, seed, simulation parameters, and final status.
- `engines` stores the per-run engine passport with degradation and failure threshold metadata.
- `telemetry_readings` and `prediction_results` now reference `engines` via `(run_id, engine_id)` and are deleted automatically with the run.
- `alerts` stores meaningful pipeline events: `window_not_ready`, `anomaly_detected`, `low_rul`, and `engine_failed`.

### Extra SQL Checks

Latest pipeline runs:

```sql
SELECT run_id, started_at, finished_at, engine_count, max_cycles, tick_seconds, status
FROM runs
ORDER BY started_at DESC
LIMIT 10;
```

Engines for the most recent runs:

```sql
SELECT e.run_id, e.engine_id, e.base_degradation_rate, e.initial_health, e.failure_threshold
FROM engines e
JOIN runs r ON r.run_id = e.run_id
ORDER BY r.started_at DESC, e.engine_id;
```

Latest alerts:

```sql
SELECT run_id, engine_id, cycle, alert_type, severity, predicted_rul, health, anomaly_code
FROM alerts
ORDER BY event_ts DESC
LIMIT 20;
```

## Streamlit Dashboard

Локальный интерфейс для демонстрации системы запускается через Streamlit и читает данные напрямую из PostgreSQL по `DATABASE_URL` из `.env`.

Установка дополнительных зависимостей:

```powershell
pip install -r requirements.txt
```

Запуск интерфейса:

```powershell
streamlit run streamlit_app.py
```

Что умеет интерфейс:

- выбирать `run_id` и `engine_id`;
- показывать KPI, графики и таблицы по `runs`, `engines`, `alerts`, `prediction_results`, `telemetry_readings`;
- запускать новый demo-run через текущий `scripts/run_pipeline.py` без изменений pipeline.
