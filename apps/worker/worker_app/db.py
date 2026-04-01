from __future__ import annotations

from functools import lru_cache

from sqlalchemy.orm import Session, sessionmaker

from shared_db.models import Base
from shared_db.session import create_engine_and_sessionmaker
from worker_app.config import get_settings


@lru_cache(maxsize=1)
def get_session_factory() -> tuple[object, sessionmaker[Session]]:
    settings = get_settings()
    return create_engine_and_sessionmaker(settings.DATABASE_URL)


def init_database() -> None:
    settings = get_settings()
    if not settings.AUTO_CREATE_DB_SCHEMA:
        return
    engine, _ = get_session_factory()
    Base.metadata.create_all(bind=engine)
