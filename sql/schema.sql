CREATE TABLE IF NOT EXISTS runs (
    run_id UUID PRIMARY KEY,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ NULL,
    seed INTEGER NULL,
    engine_count INTEGER NOT NULL,
    max_cycles INTEGER NOT NULL,
    tick_seconds DOUBLE PRECISION NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    notes TEXT NULL
);

CREATE TABLE IF NOT EXISTS engines (
    id BIGSERIAL PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    engine_id INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    base_degradation_rate DOUBLE PRECISION NULL,
    initial_health DOUBLE PRECISION NULL,
    failure_threshold DOUBLE PRECISION NULL,
    CONSTRAINT engines_run_engine_unique UNIQUE (run_id, engine_id)
);

CREATE TABLE IF NOT EXISTS telemetry_readings (
    id BIGSERIAL PRIMARY KEY,
    run_id UUID NOT NULL,
    engine_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    event_ts TIMESTAMPTZ NOT NULL,
    operating_mode TEXT NOT NULL,
    os1 DOUBLE PRECISION NOT NULL,
    os2 DOUBLE PRECISION NOT NULL,
    os3 DOUBLE PRECISION NOT NULL,
    s2 DOUBLE PRECISION NOT NULL,
    s3 DOUBLE PRECISION NOT NULL,
    s4 DOUBLE PRECISION NOT NULL,
    s6 DOUBLE PRECISION NOT NULL,
    s7 DOUBLE PRECISION NOT NULL,
    s8 DOUBLE PRECISION NOT NULL,
    s9 DOUBLE PRECISION NOT NULL,
    s11 DOUBLE PRECISION NOT NULL,
    s12 DOUBLE PRECISION NOT NULL,
    s13 DOUBLE PRECISION NOT NULL,
    s14 DOUBLE PRECISION NOT NULL,
    s15 DOUBLE PRECISION NOT NULL,
    s17 DOUBLE PRECISION NOT NULL,
    s20 DOUBLE PRECISION NOT NULL,
    s21 DOUBLE PRECISION NOT NULL,
    sim_true_rul DOUBLE PRECISION,
    health DOUBLE PRECISION,
    anomaly_code TEXT,
    CONSTRAINT telemetry_run_engine_cycle_unique UNIQUE (run_id, engine_id, cycle),
    CONSTRAINT telemetry_readings_engine_fk
        FOREIGN KEY (run_id, engine_id)
        REFERENCES engines(run_id, engine_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_telemetry_run_engine_cycle_desc
    ON telemetry_readings (run_id, engine_id, cycle DESC);

CREATE TABLE IF NOT EXISTS prediction_results (
    id BIGSERIAL PRIMARY KEY,
    run_id UUID NOT NULL,
    engine_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    event_ts TIMESTAMPTZ NOT NULL,
    model_name TEXT NOT NULL,
    window_size INTEGER NOT NULL,
    predicted_rul DOUBLE PRECISION NOT NULL,
    is_window_ready BOOLEAN NOT NULL,
    telemetry_rows_used INTEGER NOT NULL,
    CONSTRAINT prediction_run_engine_cycle_model_unique
        UNIQUE (run_id, engine_id, cycle, model_name),
    CONSTRAINT prediction_results_engine_fk
        FOREIGN KEY (run_id, engine_id)
        REFERENCES engines(run_id, engine_id)
        ON DELETE CASCADE
);


CREATE INDEX IF NOT EXISTS idx_predictions_run_engine_cycle_desc
    ON prediction_results (run_id, engine_id, cycle DESC);

CREATE TABLE IF NOT EXISTS alerts (
    id BIGSERIAL PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    engine_id INTEGER NOT NULL,
    cycle INTEGER NOT NULL,
    event_ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    alert_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    predicted_rul DOUBLE PRECISION NULL,
    health DOUBLE PRECISION NULL,
    anomaly_code TEXT NULL,
    is_acknowledged BOOLEAN NOT NULL DEFAULT FALSE,
    CONSTRAINT alerts_engine_fk
        FOREIGN KEY (run_id, engine_id)
        REFERENCES engines(run_id, engine_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_alerts_run_engine_event_desc
    ON alerts (run_id, engine_id, event_ts DESC);

CREATE INDEX IF NOT EXISTS idx_alerts_run_type_event_desc
    ON alerts (run_id, alert_type, event_ts DESC);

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
SELECT
    source.run_id,
    MIN(source.event_ts) AS started_at,
    MAX(source.event_ts) AS finished_at,
    NULL AS seed,
    COUNT(DISTINCT source.engine_id) AS engine_count,
    MAX(source.cycle) AS max_cycles,
    0.0 AS tick_seconds,
    'finished' AS status,
    'backfilled from legacy data' AS notes
FROM (
    SELECT run_id, engine_id, cycle, event_ts FROM telemetry_readings
    UNION ALL
    SELECT run_id, engine_id, cycle, event_ts FROM prediction_results
) AS source
GROUP BY source.run_id
ON CONFLICT (run_id) DO NOTHING;

INSERT INTO engines (
    run_id,
    engine_id,
    base_degradation_rate,
    initial_health,
    failure_threshold
)
SELECT DISTINCT
    source.run_id,
    source.engine_id,
    NULL::DOUBLE PRECISION AS base_degradation_rate,
    NULL::DOUBLE PRECISION AS initial_health,
    NULL::DOUBLE PRECISION AS failure_threshold
FROM (
    SELECT run_id, engine_id FROM telemetry_readings
    UNION
    SELECT run_id, engine_id FROM prediction_results
) AS source
ON CONFLICT (run_id, engine_id) DO NOTHING;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'telemetry_readings_engine_fk'
    ) THEN
        ALTER TABLE telemetry_readings
            ADD CONSTRAINT telemetry_readings_engine_fk
            FOREIGN KEY (run_id, engine_id)
            REFERENCES engines(run_id, engine_id)
            ON DELETE CASCADE;
    END IF;
END $$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'prediction_results_engine_fk'
    ) THEN
        ALTER TABLE prediction_results
            ADD CONSTRAINT prediction_results_engine_fk
            FOREIGN KEY (run_id, engine_id)
            REFERENCES engines(run_id, engine_id)
            ON DELETE CASCADE;
    END IF;
END $$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'alerts_engine_fk'
    ) THEN
        ALTER TABLE alerts
            ADD CONSTRAINT alerts_engine_fk
            FOREIGN KEY (run_id, engine_id)
            REFERENCES engines(run_id, engine_id)
            ON DELETE CASCADE;
    END IF;
END $$;
