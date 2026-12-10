"""Injectable clock. The simulated session date comes from --session-date (assumption A8).

All datetimes in ServiceMate are naive local datetimes (no tzinfo).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from datetime import time as dtime
from typing import Protocol, Union, runtime_checkable

DateLike = Union[str, date, datetime]


@runtime_checkable
class Clock(Protocol):
    def now(self) -> datetime: ...


def parse_session_date(value: DateLike) -> date:
    """Accept 'YYYY-MM-DD', a date or a datetime; raise ValueError for anything else."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def parse_clock_time(value: str | dtime) -> dtime:
    """Accept 'HH:MM' (or 'HH:MM:SS') or a time."""
    if isinstance(value, dtime):
        return value
    return dtime.fromisoformat(str(value))


class SystemClock:
    def now(self) -> datetime:
        return datetime.now()


class FrozenClock:
    """Fixed time for tests; advance() simulates time passing, for example pending-action expiry."""

    def __init__(self, start: DateLike, start_time: str | dtime = "09:00") -> None:
        if isinstance(start, datetime):
            self._now = start
        else:
            self._now = datetime.combine(parse_session_date(start), parse_clock_time(start_time))

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)


class SessionClock:
    """Simulated date with real elapsed time.

    now() = session date at start_time + wall-clock seconds since construction, so a confirmation
    that waits 10 real minutes expires even though the date is simulated.
    """

    def __init__(
        self,
        session_date: DateLike,
        start_time: str | dtime = "09:00",
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._base = datetime.combine(
            parse_session_date(session_date), parse_clock_time(start_time)
        )
        self._monotonic = monotonic
        self._t0 = monotonic()

    def now(self) -> datetime:
        return self._base + timedelta(seconds=self._monotonic() - self._t0)
