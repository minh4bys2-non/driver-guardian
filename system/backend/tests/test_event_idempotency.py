import os
import unittest
from datetime import datetime

from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import IntegrityError

os.environ.setdefault("DB_USER", "test_user")
os.environ.setdefault("DB_PASSWORD", "test_password")
os.environ.setdefault("DB_HOST", "127.0.0.1")
os.environ.setdefault("DB_PORT", "1521")
os.environ.setdefault("DB_SERVICE", "FREEPDB1")

from app.auth.dependencies import get_current_user
from app.database import get_db
from app.main import app


def sample_event(**overrides):
    row = {
        "event_id": 77,
        "session_id": 42,
        "event_time": datetime(2026, 12, 5, 10, 0, 0),
        "driver_state": "DANGER",
        "alert_level": 2,
        "confidence": 0.92,
        "drowsiness_score": None,
        "ear_value": None,
        "mar_value": None,
        "head_pose": None,
        "duration_ms": 2100,
        "acknowledged": "N",
        "sync_status": "SYNCED",
        "client_event_id": "evt-42-1-1700000000",
    }
    row.update(overrides)
    return row


class FakeResult:
    def __init__(self, *, one=None, first=None):
        self._one = one
        self._first = first

    def mappings(self):
        return self

    def one(self):
        return self._one

    def first(self):
        return self._first


class ScriptedDatabase:
    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = []
        self.commits = 0
        self.rollbacks = 0

    def execute(self, statement, parameters=None):
        self.calls.append((str(statement), parameters or {}))
        nxt = self.steps.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


class EventIdempotencyTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        )
        app.dependency_overrides[get_current_user] = lambda: {
            "user_id": 1,
            "google_sub": "sub-1",
            "email": "driver@driverguardian.com",
            "display_name": "Lan",
            "avatar_url": None,
            "role": "DRIVER",
            "driver_id": 1,
            "is_active": "Y",
            "driver_code": "DRV001",
            "driver_full_name": "Lan",
        }

    async def asyncTearDown(self):
        app.dependency_overrides.clear()
        await self.client.aclose()

    def use_database(self, database):
        def dependency():
            yield database

        app.dependency_overrides[get_db] = dependency

    async def test_duplicate_post_returns_existing_event_without_incrementing_alerts(self):
        existing = sample_event()
        db = ScriptedDatabase([
            FakeResult(first={"session_id": 42, "driver_id": 1, "status": "ACTIVE"}),
            FakeResult(first=existing),
        ])
        self.use_database(db)

        resp = await self.client.post(
            "/events",
            json={
                "session_id": 42,
                "driver_state": "DANGER",
                "alert_level": 2,
                "confidence": 0.92,
                "duration_ms": 2100,
                "client_event_id": "evt-42-1-1700000000",
            },
        )
        self.assertEqual(resp.status_code, 201)
        body = resp.json()
        self.assertEqual(body["event_id"], 77)
        self.assertEqual(body["client_event_id"], "evt-42-1-1700000000")
        # Must NOT have executed INSERT or UPDATE DRIVING_SESSIONS
        self.assertEqual(len(db.calls), 2)
        self.assertEqual(db.commits, 1)

    async def test_duplicate_post_after_session_completed_still_returns_existing_event(self):
        existing = sample_event()
        db = ScriptedDatabase([
            FakeResult(first={"session_id": 42, "driver_id": 1, "status": "COMPLETED"}),
            FakeResult(first=existing),
        ])
        self.use_database(db)

        resp = await self.client.post(
            "/events",
            json={
                "session_id": 42,
                "driver_state": "DANGER",
                "alert_level": 2,
                "client_event_id": "evt-42-1-1700000000",
            },
        )
        self.assertEqual(resp.status_code, 201)
        self.assertEqual(resp.json()["event_id"], 77)

    async def test_concurrent_race_integrity_error_returns_existing_event(self):
        existing = sample_event()
        db = ScriptedDatabase([
            FakeResult(first={"session_id": 42, "driver_id": 1, "status": "ACTIVE"}),
            FakeResult(first=None),  # initial check missed concurrent writer
            IntegrityError("INSERT", {}, Exception("ORA-00001 unique constraint violated")),
            FakeResult(first=existing),  # fallback read after rollback finds winner
        ])
        self.use_database(db)

        resp = await self.client.post(
            "/events",
            json={
                "session_id": 42,
                "driver_state": "DANGER",
                "alert_level": 2,
                "client_event_id": "evt-42-1-1700000000",
            },
        )
        self.assertEqual(resp.status_code, 201)
        self.assertEqual(resp.json()["event_id"], 77)
        self.assertEqual(db.rollbacks, 1)

    async def test_other_driver_cannot_post_event_with_client_event_id(self):
        db = ScriptedDatabase([
            FakeResult(first={"session_id": 42, "driver_id": 999, "status": "ACTIVE"}),
        ])
        self.use_database(db)

        resp = await self.client.post(
            "/events",
            json={
                "session_id": 42,
                "driver_state": "DANGER",
                "alert_level": 2,
                "client_event_id": "evt-42-1-1700000000",
            },
        )
        self.assertEqual(resp.status_code, 403)
