"""MySQL 用户表与 SQLAlchemy 引擎（AUTH_BACKEND=mysql 时使用）。"""

from __future__ import annotations

from sqlalchemy import Column, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from core.settings import settings

_engine = None
_SessionLocal: sessionmaker[Session] | None = None


class Base(DeclarativeBase):
    """SQLAlchemy 声明式基类。"""


class UserModel(Base):
    """users 表 ORM 映射。"""

    __tablename__ = "users"

    user_id = Column(String(64), primary_key=True)
    username = Column(String(32), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(String(64), nullable=False)


def get_engine():
    """获取 MySQL 引擎单例。"""
    global _engine
    if _engine is None:
        if not settings.database_url:
            raise RuntimeError("缺少 DATABASE_URL，无法使用 MySQL 用户存储。")
        _engine = create_engine(
            settings.database_url,
            pool_pre_ping=True,
            pool_recycle=3600,
        )
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """获取 Session 工厂单例。"""
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), autoflush=False, autocommit=False)
    return _SessionLocal


def init_db() -> None:
    """自动创建 users 表（若不存在）。"""
    Base.metadata.create_all(get_engine())


def session_scope() -> Session:
    """创建一个新的数据库 Session。"""
    return get_session_factory()()
