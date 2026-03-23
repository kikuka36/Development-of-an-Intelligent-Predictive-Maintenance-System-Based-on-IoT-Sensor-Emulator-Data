from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rul_iot.settings import AppSettings


def main() -> None:
    settings = AppSettings.from_env()
    schema_path = settings.project_root / "sql" / "schema.sql"
    schema_sql = schema_path.read_text(encoding="utf-8")

    try:
        import psycopg
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "psycopg is not installed. Install dependencies from requirements.txt before initializing PostgreSQL."
        ) from exc

    with psycopg.connect(settings.database_url, autocommit=True) as connection:
        with connection.cursor() as cursor:
            cursor.execute(schema_sql)

    print(f"Schema applied successfully from {schema_path}")


if __name__ == "__main__":
    main()
