from datetime import datetime

import pytest

from servicemate.clock import Clock, FrozenClock, SessionClock, SystemClock, parse_session_date


def test_frozen_clock_combines_session_date_and_start_time():
    assert FrozenClock("2026-12-08").now() == datetime(2026, 12, 8, 9, 0)
    assert FrozenClock("2026-12-08", "14:30").now() == datetime(2026, 12, 8, 14, 30)


def test_frozen_clock_advance_moves_time_forward():
    clock = FrozenClock("2026-12-08")
    clock.advance(600)
    assert clock.now() == datetime(2026, 12, 8, 9, 10)


def test_session_clock_adds_elapsed_wall_time_to_the_simulated_date():
    ticks = iter([100.0, 100.0, 160.0, 4600.0])
    clock = SessionClock("2026-12-22", "09:00", monotonic=lambda: next(ticks))
    assert clock.now() == datetime(2026, 12, 22, 9, 0)  # 0 s elapsed
    assert clock.now() == datetime(2026, 12, 22, 9, 1)  # 60 s elapsed
    assert clock.now() == datetime(2026, 12, 22, 10, 15)  # 4500 s elapsed


def test_parse_session_date_accepts_iso_strings_and_rejects_garbage():
    assert parse_session_date("2026-12-01").isoformat() == "2026-12-01"
    with pytest.raises(ValueError):
        parse_session_date("01/12/2026")


def test_clocks_satisfy_the_protocol():
    assert isinstance(SystemClock(), Clock)
    assert isinstance(FrozenClock("2026-12-01"), Clock)
    assert isinstance(SystemClock().now(), datetime)
