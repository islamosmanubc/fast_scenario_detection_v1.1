from __future__ import annotations

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from shared_db.models import Base
from shared_db.session import create_engine_and_sessionmaker


@lru_cache(maxsize=1)
def _session_factory() -> tuple[object, sessionmaker[Session]]:
    settings = get_settings()
    return create_engine_and_sessionmaker(settings.DATABASE_URL)


def get_db_session() -> Generator[Session, None, None]:
    _, session_factory = _session_factory()
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


def init_database() -> None:
    settings = get_settings()
    if not settings.AUTO_CREATE_DB_SCHEMA:
        return
    engine, _ = _session_factory()
    Base.metadata.create_all(bind=engine)
