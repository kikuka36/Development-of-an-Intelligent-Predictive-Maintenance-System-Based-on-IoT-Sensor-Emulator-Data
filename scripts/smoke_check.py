from __future__ import annotations

import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rul_iot.model import load_model_bundle
from rul_iot.settings import AppSettings
from rul_iot.simulator import StateBasedSimulator


def main() -> None:
    settings = AppSettings.from_env().with_overrides(
        sim_engine_count=1,
        sim_max_cycles=60,
        sim_tick_seconds=0.0,
        sim_random_seed=42,
    )
    model_bundle = load_model_bundle(settings.model_config_path, settings.model_joblib_path)
    simulator = StateBasedSimulator(model_bundle.config, settings)
    state = simulator.create_engine_states(1)[0]

    rows = [simulator.step(state) for _ in range(model_bundle.config.final_window)]

    X = model_bundle.feature_builder.build_feature_vector(rows)
    assert X.shape == (1, len(model_bundle.config.feature_names))
    assert model_bundle.feature_builder.feature_names == model_bundle.config.feature_names

    prediction = model_bundle.predict_from_rows(rows)
    assert isinstance(prediction, float)
    assert math.isfinite(prediction)
    assert prediction >= 0.0

    print("Smoke check passed.")
    print(f"Window rows: {len(rows)}")
    print(f"Feature count: {X.shape[1]}")
    print(f"Predicted RUL: {prediction:.3f}")


if __name__ == "__main__":
    main()
