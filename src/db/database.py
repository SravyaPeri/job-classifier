"""Database engine and session factory."""

from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from src.config import settings
from src.db.models import Base
from src.utils.logging import get_logger

log = get_logger(__name__)


def _build_engine():
    pool_kwargs = (
        {"pool_size": 1, "max_overflow": 0}
        if settings.is_testing
        else {"pool_size": 10, "max_overflow": 20, "pool_recycle": 3600}
    )

    engine = create_engine(
        settings.database_url,
        echo=settings.environment == "development",  # log SQL in dev only
        pool_timeout=30,
        pool_pre_ping=True,  # verify connection health before each use
        **pool_kwargs,
    )

    log.info("database_engine_created", url=settings.database_url.split("@")[-1])
    return engine


engine = _build_engine()

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,  # prevents "DetachedInstanceError" after commit
)


def create_tables() -> None:
    """
    Create all database tables defined in models.py.

    checkfirst=True tells SQLAlchemy to issue CREATE TABLE IF NOT EXISTS,
    so it skips tables that already exist instead of raising a UniqueViolation
    on the postgres system catalog when the app restarts against an existing DB.
    """
    try:
        Base.metadata.create_all(bind=engine, checkfirst=True)
        log.info("database_tables_created")
    except Exception as exc:
        log.warning("database_tables_already_exist", error=str(exc))


def drop_tables() -> None:
    Base.metadata.drop_all(bind=engine)


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_connection() -> bool:
    """
    Returns True if the database is reachable. Used in health checks.
    """
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        log.warning("database_health_check_failed", error=str(exc))
        return False
