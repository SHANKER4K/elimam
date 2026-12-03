"""#59: a busy pool makes callers wait instead of failing at once."""

import os
import threading
import time

import pytest

os.environ.setdefault("DATABASE_POOL_MIN", "0")  # import must not need a live database
for name in ("HOST", "USER", "NAME", "PASSWORD", "PORT"):
    os.environ.setdefault(f"DATABASE_{name}", "x")

import db.connection as db  # noqa: E402


class _Conn:
    def rollback(self):
        pass


class _Pool:
    def getconn(self):
        return _Conn()

    def putconn(self, conn):
        pass


@pytest.fixture
def one_slot(monkeypatch):
    monkeypatch.setattr(db, "connection_pool", _Pool())
    monkeypatch.setattr(db, "_free", threading.BoundedSemaphore(1))


def test_a_second_caller_waits_for_the_connection(one_slot):
    def hold():
        with db.get_conn():
            time.sleep(0.2)

    holder = threading.Thread(target=hold)
    holder.start()
    time.sleep(0.05)
    with db.get_conn() as conn:
        assert conn is not None
    holder.join()


def test_it_gives_up_after_the_timeout(one_slot, monkeypatch):
    monkeypatch.setattr(db, "_WAIT_SECONDS", 0.05)
    with db.get_conn():
        with pytest.raises(db.pg_pool.PoolError):
            with db.get_conn():
                pass
    with db.get_conn():  # the slot was returned
        pass
