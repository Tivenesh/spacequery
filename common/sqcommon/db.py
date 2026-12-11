"""Plain psycopg3. Every function takes a connection, so tests can pass a connection from any pool."""
from pathlib import Path
import psycopg
from psycopg.rows import dict_row

SCHEMA = (Path(__file__).parent / "schema.sql").read_text()


def connect(dsn: str, autocommit: bool = True) -> psycopg.Connection:
    return psycopg.connect(dsn, autocommit=autocommit, row_factory=dict_row)


def migrate(dsn: str):
    with connect(dsn) as c:
        c.execute("SELECT pg_advisory_lock(727001)")        # two services may start at once
        try:
            c.execute(SCHEMA)
        finally:
            c.execute("SELECT pg_advisory_unlock(727001)")


def vec(v) -> str:
    """pgvector text literal, no client library needed: cast with %s::vector."""
    return "[" + ",".join(f"{float(x):.7g}" for x in v) + "]"
