from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rul_iot.db import PostgresRepository
from rul_iot.model import load_model_bundle
from rul_iot.pipeline import OnlinePipeline
from rul_iot.settings import AppSettings
from rul_iot.simulator import StateBasedSimulator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local IoT RUL online pipeline.")
    parser.add_argument("--engines", type=int, default=None, help="Number of simulated engines.")
    parser.add_argument("--max-cycles", type=int, default=None, help="Maximum global cycles.")
    parser.add_argument("--tick-seconds", type=float, default=None, help="Delay between global ticks.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for the simulator.")
    parser.add_argument("--control-file", type=str, default=None, help="Optional path to a local runtime control file.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    settings = AppSettings.from_env().with_overrides(
        sim_engine_count=args.engines,
        sim_max_cycles=args.max_cycles,
        sim_tick_seconds=args.tick_seconds,
        sim_random_seed=args.seed,
    )
    model_bundle = load_model_bundle(settings.model_config_path, settings.model_joblib_path)
    repository = PostgresRepository(settings.database_url, model_bundle.config.sensors)
    simulator = StateBasedSimulator(model_bundle.config, settings)
    pipeline = OnlinePipeline(
        settings,
        repository,
        model_bundle,
        simulator,
        control_file=args.control_file,
    )
    pipeline.run()


if __name__ == "__main__":
    main()
