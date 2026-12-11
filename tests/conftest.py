import os, sys
from pathlib import Path
import pytest, psycopg

ROOT = Path(__file__).resolve().parents[1]
for p in ("common", "api", "worker", "."):
    sys.path.insert(0, str(ROOT / p))

ADMIN = os.environ.get("SQ_TEST_ADMIN_URL", "postgresql://sq:sq@127.0.0.1:55432/postgres")
TEST_DB = "sq_test"


@pytest.fixture(scope="session")
def dsn():
    """A dedicated `sq_test` database on the compose Postgres (pgvector). Created once, emptied per test, never touches `sq`."""
    with psycopg.connect(ADMIN, autocommit=True) as c:
        if not c.execute("SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,)).fetchone():
            c.execute(f'CREATE DATABASE "{TEST_DB}"')
    url = ADMIN.rsplit("/", 1)[0] + "/" + TEST_DB
    from sqcommon import db
    db.migrate(url)
    return url


@pytest.fixture()
def conn(dsn):
    from sqcommon import db
    c = db.connect(dsn)
    c.execute("DELETE FROM scenes")            # cascades to jobs, events, objects, metrics
    yield c
    c.close()
