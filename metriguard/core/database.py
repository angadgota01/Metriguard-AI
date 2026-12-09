"""Database engine, session management and schema initialisation."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from .config import ROOT_DIR, ensure_directories, get_settings
from .models import Base, User

logger = logging.getLogger(__name__)

_engine: Engine | None = None
_SessionFactory: sessionmaker[Session] | None = None
_init_lock = threading.Lock()
_initialised = False


def _resolve_sqlite_path(url: str) -> str:
    """Make relative SQLite paths absolute and ensure the parent dir exists.

    Streamlit may run with a different working directory than the repo root,
    so a bare ``sqlite:///data/metriguard.db`` would otherwise land in the
    wrong place (or fail outright).
    """
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        return url
    raw = url[len(prefix):]
    if raw == ":memory:" or raw.startswith(":memory:"):
        return url
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT_DIR / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"{prefix}{path}"


def get_engine() -> Engine:
    """Return the process-wide engine, creating it on first use."""
    global _engine, _SessionFactory
    if _engine is not None:
        return _engine

    settings = get_settings()
    url = _resolve_sqlite_path(settings.database_url)
    is_sqlite = url.startswith("sqlite")

    kwargs: dict = {"future": True, "echo": False}
    if is_sqlite:
        # Streamlit runs script reruns across threads; SQLite objects are
        # otherwise pinned to their creating thread.
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}

    _engine = create_engine(url, **kwargs)

    if is_sqlite:

        @event.listens_for(_engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _record):  # pragma: no cover - driver hook
            cur = dbapi_conn.cursor()
            # WAL keeps readers unblocked while an inspection is being written.
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.close()

    _SessionFactory = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    if _SessionFactory is None:
        get_engine()
    assert _SessionFactory is not None
    return _SessionFactory


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope: commits on success, rolls back on any exception."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(seed: bool | None = None) -> None:
    """Create tables (if absent) and seed baseline data. Safe to call repeatedly."""
    global _initialised
    with _init_lock:
        if _initialised:
            return
        ensure_directories()
        engine = get_engine()
        Base.metadata.create_all(engine)
        _add_missing_columns(engine)

        settings = get_settings()
        do_seed = settings.seed_demo_data if seed is None else seed

        # Import here to avoid a circular import at module load time.
        from .security import ensure_default_users
        from ..compliance.engine import sync_rules_to_db

        with session_scope() as session:
            ensure_default_users(session)
            sync_rules_to_db(session)

        if do_seed:
            from ..demo.seed import seed_demo_data

            try:
                seed_demo_data()
            except Exception:
                # A demo-seed failure must never prevent the app from starting.
                logger.exception("Demo data seeding failed; continuing without it.")

        _initialised = True


def _add_missing_columns(engine: Engine) -> None:
    """Additive, idempotent schema upgrade for databases created by older builds.

    ``create_all`` never alters an existing table, so a nullable column added
    to a model would otherwise be missing from a database created earlier.
    Only nullable columns are added, so no backfill is needed.
    """
    from sqlalchemy import inspect, text

    inspector = inspect(engine)
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if not inspector.has_table(table.name):
                continue
            present = {c["name"] for c in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in present or not column.nullable:
                    continue
                ddl = column.type.compile(dialect=engine.dialect)
                conn.execute(text(f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {ddl}'))
                logger.info("Added column %s.%s", table.name, column.name)


def reset_db() -> None:
    """Drop and recreate every table. Used by tests and the Settings page."""
    global _initialised
    engine = get_engine()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    _initialised = False


def user_count() -> int:
    with session_scope() as session:
        return len(session.execute(select(User.id)).all())
