#!/bin/sh
# Wait for the database, apply migrations, then hand over to the server process.
set -eu

WAIT_SECONDS="${DB_WAIT_SECONDS:-60}"

python - <<'PY'
import os, sys, time
from sqlalchemy import create_engine, text

url, deadline = os.environ["DATABASE_URL"], time.time() + int(os.environ.get("DB_WAIT_SECONDS", "60"))
engine = create_engine(url)
while True:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        break
    except Exception as exc:  # noqa: BLE001
        if time.time() > deadline:
            print(f"entrypoint: database not reachable after {os.environ.get('DB_WAIT_SECONDS', '60')}s ({type(exc).__name__})", file=sys.stderr)
            sys.exit(1)
        time.sleep(1)
print("entrypoint: database is up", flush=True)
PY

if [ "${RUN_MIGRATIONS:-true}" = "true" ]; then
  echo "entrypoint: applying migrations"
  alembic upgrade head
fi

exec "$@"
