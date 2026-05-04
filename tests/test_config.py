from __future__ import annotations

from src.config import get_settings


def test_pg_required_env(monkeypatch):
    monkeypatch.setenv("PG_REQUIRED", "true")
    monkeypatch.delenv("PGHOST", raising=False)
    s = get_settings()
    assert s.require_db is True


def test_pg_required_default(monkeypatch):
    monkeypatch.delenv("PG_REQUIRED", raising=False)
    monkeypatch.setenv("PGHOST", "localhost")
    s = get_settings()
    assert s.require_db is False
