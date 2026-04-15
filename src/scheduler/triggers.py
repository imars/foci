"""Trigger parsing and next-fire computation for the Loki scheduler.

Three trigger kinds:
  - CronTrigger      5-field cron expression (minute hour dom month dow)
  - IntervalTrigger  fixed period in seconds
  - OnceTrigger      fires exactly once at a specific unix timestamp

Inputs accepted by parse_trigger():
  - Raw 5-field cron:     "0 9 * * *", "*/15 * * * 1-5", "0 0 1,15 * *"
  - Named schedules:      @yearly, @annually, @monthly, @weekly, @daily,
                          @midnight, @hourly
  - Interval mini-DSL:    "every 30s", "every 15m", "every 2h", "every 1d"
  - Daily-time mini-DSL:  "at 9am", "at 14:30", "at 9:05pm"
  - Relative one-shot:    "in 5 minutes", "in 2 hours", "in 30 seconds"
  - Named one-shot:       "tomorrow 9am", "tomorrow 14:30"
  - ISO8601 one-shot:     "2026-04-20T09:00:00", "2026-04-20 09:00"

Times given in "human" mini-DSL forms (at/in/tomorrow) are interpreted in
the host's local timezone, then converted to a UTC unix timestamp for
storage. Raw cron expressions are evaluated in local time as well, matching
standard crontab(5) behaviour.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Set, Tuple


class TriggerParseError(ValueError):
    """Raised when a trigger spec cannot be parsed."""


# ─── Public API ──────────────────────────────────────────────────────────────


@dataclass
class Trigger:
    """Base class. Subclasses implement next_after()."""

    kind: str = ""

    def next_after(self, now_unix: int) -> Optional[int]:
        """Return the next fire time at or after now_unix, or None if exhausted."""
        raise NotImplementedError

    def canonical(self) -> str:
        """Return a canonical string form for storage."""
        raise NotImplementedError


@dataclass
class CronTrigger(Trigger):
    expr: str = ""
    minutes: Set[int] = field(default_factory=set)
    hours: Set[int] = field(default_factory=set)
    doms: Set[int] = field(default_factory=set)  # 1..31
    months: Set[int] = field(default_factory=set)  # 1..12
    dows: Set[int] = field(default_factory=set)  # 0..6, Sunday=0
    dom_star: bool = False
    dow_star: bool = False

    def __post_init__(self) -> None:
        self.kind = "cron"

    def canonical(self) -> str:
        return self.expr

    def next_after(self, now_unix: int) -> Optional[int]:
        # Cron is interpreted in local time.
        now_local = datetime.fromtimestamp(now_unix).replace(second=0, microsecond=0)
        # Advance by one minute so we never return "now" itself.
        candidate = now_local + timedelta(minutes=1)
        # Bounded search: up to 4 years ahead handles every legal cron.
        limit = candidate + timedelta(days=366 * 4)
        while candidate <= limit:
            if candidate.month not in self.months:
                candidate = _advance_month(candidate)
                continue
            if not self._day_matches(candidate):
                candidate = _advance_day(candidate)
                continue
            if candidate.hour not in self.hours:
                candidate = _advance_hour(candidate)
                continue
            if candidate.minute not in self.minutes:
                candidate = _advance_minute(candidate)
                continue
            return int(candidate.timestamp())
        return None

    def _day_matches(self, dt: datetime) -> bool:
        # Cron quirk: when BOTH dom and dow are restricted (not "*"), the
        # match is their UNION; when one is "*", only the other restricts.
        dom_ok = dt.day in self.doms
        # Python weekday(): Mon=0..Sun=6. Cron: Sun=0..Sat=6. Also, cron
        # allows 7 as Sunday, which we normalise during parsing.
        cron_dow = (dt.weekday() + 1) % 7
        dow_ok = cron_dow in self.dows
        if self.dom_star and self.dow_star:
            return True
        if self.dom_star:
            return dow_ok
        if self.dow_star:
            return dom_ok
        return dom_ok or dow_ok


@dataclass
class IntervalTrigger(Trigger):
    seconds: int = 0
    anchor: int = 0  # unix ts of the "first" theoretical fire

    def __post_init__(self) -> None:
        self.kind = "interval"

    def canonical(self) -> str:
        return f"every {self.seconds}s"

    def next_after(self, now_unix: int) -> Optional[int]:
        if self.seconds <= 0:
            return None
        # Align to anchor so repeated fires don't drift.
        delta = now_unix - self.anchor
        if delta < 0:
            return self.anchor
        steps = (delta // self.seconds) + 1
        return self.anchor + steps * self.seconds


@dataclass
class OnceTrigger(Trigger):
    at_unix: int = 0

    def __post_init__(self) -> None:
        self.kind = "once"

    def canonical(self) -> str:
        return datetime.fromtimestamp(self.at_unix, tz=timezone.utc).isoformat()

    def next_after(self, now_unix: int) -> Optional[int]:
        return self.at_unix if self.at_unix > now_unix else None


# ─── Parser ──────────────────────────────────────────────────────────────────


NAMED_SCHEDULES = {
    "@yearly": "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
    "@monthly": "0 0 1 * *",
    "@weekly": "0 0 * * 0",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@hourly": "0 * * * *",
}


def parse_trigger(spec: str, now_unix: Optional[int] = None) -> Trigger:
    """Parse any supported trigger form into a Trigger instance.

    now_unix is used as the "reference now" for relative specs like
    "in 5 minutes" or "tomorrow 9am". Defaults to real wall clock.
    """
    if not spec or not isinstance(spec, str):
        raise TriggerParseError(f"empty or non-string trigger spec: {spec!r}")
    s = spec.strip().lower()
    if now_unix is None:
        now_unix = int(datetime.now().timestamp())

    # Named schedules → canonical cron
    if s in NAMED_SCHEDULES:
        return _parse_cron(NAMED_SCHEDULES[s])

    # every <n><unit>  or  every <n> <unit>
    m = re.fullmatch(
        r"every\s+(\d+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)",
        s,
    )
    if m:
        n = int(m.group(1))
        unit = m.group(2)
        seconds = _unit_to_seconds(n, unit)
        if seconds <= 0:
            raise TriggerParseError(f"interval must be positive: {spec!r}")
        return IntervalTrigger(seconds=seconds, anchor=now_unix)

    # in <n> <unit>
    m = re.fullmatch(
        r"in\s+(\d+)\s+(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)",
        s,
    )
    if m:
        n = int(m.group(1))
        unit = m.group(2)
        seconds = _unit_to_seconds(n, unit)
        return OnceTrigger(at_unix=now_unix + seconds)

    # at HH:MM  or  at Ham/pm  or  at H:MMam/pm  (today if still future, else tomorrow)
    m = re.fullmatch(r"at\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", s)
    if m:
        return _parse_clock_spec(m, now_unix, day_offset=0, allow_rollover=True)

    # tomorrow [at] HH:MM/Ham
    m = re.fullmatch(r"tomorrow(?:\s+at)?\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", s)
    if m:
        return _parse_clock_spec(m, now_unix, day_offset=1, allow_rollover=False)

    # ISO 8601 one-shot
    iso = _try_parse_iso(spec)
    if iso is not None:
        return OnceTrigger(at_unix=iso)

    # Fall through to raw 5-field cron
    return _parse_cron(spec)


# ─── Cron parsing ────────────────────────────────────────────────────────────


def _parse_cron(expr: str) -> CronTrigger:
    parts = expr.strip().split()
    if len(parts) != 5:
        raise TriggerParseError(
            f"cron expression must have 5 fields (got {len(parts)}): {expr!r}"
        )
    minute_f, hour_f, dom_f, month_f, dow_f = parts
    minutes = _parse_field(minute_f, 0, 59)
    hours = _parse_field(hour_f, 0, 23)
    doms = _parse_field(dom_f, 1, 31)
    months = _parse_field(month_f, 1, 12)
    dows_raw = _parse_field(dow_f, 0, 7)
    # Normalise 7→0 (Sunday)
    dows = {d % 7 for d in dows_raw}
    return CronTrigger(
        expr=" ".join(parts),
        minutes=minutes,
        hours=hours,
        doms=doms,
        months=months,
        dows=dows,
        dom_star=(dom_f == "*"),
        dow_star=(dow_f == "*"),
    )


def _parse_field(field_str: str, lo: int, hi: int) -> Set[int]:
    """Parse a single cron field into a set of ints within [lo, hi]."""
    result: Set[int] = set()
    for piece in field_str.split(","):
        result.update(_parse_piece(piece, lo, hi))
    return result


def _parse_piece(piece: str, lo: int, hi: int) -> Set[int]:
    step = 1
    if "/" in piece:
        rng_part, step_str = piece.split("/", 1)
        try:
            step = int(step_str)
        except ValueError as e:
            raise TriggerParseError(f"invalid cron step: {piece!r}") from e
        if step <= 0:
            raise TriggerParseError(f"cron step must be positive: {piece!r}")
    else:
        rng_part = piece

    if rng_part == "*":
        start, end = lo, hi
    elif "-" in rng_part:
        a, b = rng_part.split("-", 1)
        try:
            start, end = int(a), int(b)
        except ValueError as e:
            raise TriggerParseError(f"invalid cron range: {piece!r}") from e
    else:
        try:
            start = int(rng_part)
        except ValueError as e:
            raise TriggerParseError(f"invalid cron value: {piece!r}") from e
        end = start if "/" not in piece else hi

    if start < lo or end > hi or start > end:
        raise TriggerParseError(
            f"cron value out of range [{lo},{hi}]: {piece!r}"
        )
    return set(range(start, end + 1, step))


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _unit_to_seconds(n: int, unit: str) -> int:
    if unit in ("s", "sec", "secs", "second", "seconds"):
        return n
    if unit in ("m", "min", "mins", "minute", "minutes"):
        return n * 60
    if unit in ("h", "hr", "hrs", "hour", "hours"):
        return n * 3600
    if unit in ("d", "day", "days"):
        return n * 86400
    raise TriggerParseError(f"unknown time unit: {unit!r}")


def _parse_clock_spec(
    m: re.Match, now_unix: int, day_offset: int, allow_rollover: bool
) -> OnceTrigger:
    hour = int(m.group(1))
    minute = int(m.group(2)) if m.group(2) else 0
    suffix = m.group(3)
    if suffix == "am":
        if hour == 12:
            hour = 0
    elif suffix == "pm":
        if hour != 12:
            hour += 12
    if hour > 23 or minute > 59:
        raise TriggerParseError(f"invalid clock time: {m.group(0)!r}")
    now_local = datetime.fromtimestamp(now_unix)
    target = now_local.replace(
        hour=hour, minute=minute, second=0, microsecond=0
    ) + timedelta(days=day_offset)
    if allow_rollover and target.timestamp() <= now_unix:
        target = target + timedelta(days=1)
    return OnceTrigger(at_unix=int(target.timestamp()))


def _try_parse_iso(spec: str) -> Optional[int]:
    """Try to parse spec as ISO 8601. Return UTC unix ts, or None."""
    candidates = [spec.strip(), spec.strip().replace(" ", "T")]
    for cand in candidates:
        # datetime.fromisoformat is strict; accept trailing Z as UTC.
        normalised = cand[:-1] + "+00:00" if cand.endswith("Z") else cand
        try:
            dt = datetime.fromisoformat(normalised)
        except ValueError:
            continue
        if dt.tzinfo is None:
            # Naive → interpret as local time.
            return int(dt.timestamp())
        return int(dt.timestamp())
    return None


# ─── Cron field advance helpers ──────────────────────────────────────────────


def _advance_minute(dt: datetime) -> datetime:
    return (dt + timedelta(minutes=1)).replace(second=0, microsecond=0)


def _advance_hour(dt: datetime) -> datetime:
    return (dt + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)


def _advance_day(dt: datetime) -> datetime:
    return (dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)


def _advance_month(dt: datetime) -> datetime:
    # Jump to 1st of next month at 00:00.
    year = dt.year + (1 if dt.month == 12 else 0)
    month = 1 if dt.month == 12 else dt.month + 1
    return datetime(year, month, 1)
