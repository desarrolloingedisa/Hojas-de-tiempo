"""PostgreSQL connection utilities configured from the project's .env file."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, URL


ENV_FILE = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_FILE)


def get_database_name() -> str:
    """Return the configured database name."""
    database = os.getenv("DB_NAME")
    if not database:
        raise ValueError("DB_NAME is missing. Add it to the .env file.")
    return database


def get_engine() -> Engine:
    """Create a SQLAlchemy engine without exposing the password in a URL string."""
    required = ("DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise ValueError(f"Missing database environment variables: {', '.join(missing)}")

    url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        host=os.environ["DB_HOST"],
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.environ["DB_NAME"],
        query={"sslmode": os.getenv("DB_SSLMODE", "prefer")},
    )
    return create_engine(url, pool_pre_ping=True)


def test_connection(engine: Engine | None = None) -> str:
    """Open a connection and return the PostgreSQL database name."""
    database_engine = engine or get_engine()
    with database_engine.connect() as connection:
        return str(connection.execute(text("SELECT current_database()")).scalar_one())


if __name__ == "__main__":
    engine = get_engine()
    with engine.connect() as connection:
        database = connection.execute(text("SELECT current_database()")).scalar_one()
    print(f"Connected successfully to database: {database}")