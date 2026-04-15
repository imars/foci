"""Tests for src.scheduler.triggers — trigger parsing + next-fire computation."""
from datetime import datetime, timedelta

import pytest

from src.scheduler.triggers import (
    CronTrigger,
    IntervalTrigger,
    OnceTrigger,
    TriggerParseError,
    parse_trigger,
)


def _ts(y, mo, d, h=0, mi=0) -> int:
    return int(datetime(y, mo, d, h, mi).timestamp())


# ─── Cron parsing ────────────────────────────────────────────────────────────


def test_cron_star_fields():
    t = parse_trigger("* * * * *")
    assert isinstance(t, CronTrigger)
    assert t.minutes == set(range(60))
    assert t.hours == set(range(24))
    assert t.dom_star and t.dow_star


def test_cron_simple_daily():
    t = parse_trigger("0 9 * * *")
    assert isinstance(t, CronTrigger)
    assert t.minutes == {0}
    assert t.hours == {9}
    now = _ts(2026, 4, 15, 8, 30)
    nxt = t.next_after(now)
    assert nxt == _ts(2026, 4, 15, 9, 0)


def test_cron_step_minutes():
    t = parse_trigger("*/15 * * * *")
    assert t.minutes == {0, 15, 30, 45}
    now = _ts(2026, 4, 15, 10, 7)
    nxt = t.next_after(now)
    assert nxt == _ts(2026, 4, 15, 10, 15)


def test_cron_range():
    t = parse_trigger("0 9 * * 1-5")  # weekdays at 9am
    assert t.dows == {1, 2, 3, 4, 5}
    # 2026-04-18 is a Saturday; next weekday 9am is Monday 2026-04-20
    now = _ts(2026, 4, 18, 10, 0)
    nxt = t.next_after(now)
    assert nxt == _ts(2026, 4, 20, 9, 0)


def test_cron_list():
    t = parse_trigger("0 0 1,15 * *")  # 1st and 15th of month at midnight
    now = _ts(2026, 4, 2, 12, 0)
    nxt = t.next_after(now)
    assert nxt == _ts(2026, 4, 15, 0, 0)
    now2 = _ts(2026, 4, 16, 12, 0)
    nxt2 = t.next_after(now2)
    assert nxt2 == _ts(2026, 5, 1, 0, 0)


def test_cron_sunday_zero_and_seven_equivalent():
    t0 = parse_trigger("0 0 * * 0")  # Sunday
    t7 = parse_trigger("0 0 * * 7")  # also Sunday
    assert t0.dows == t7.dows == {0}


def test_cron_dom_and_dow_union():
    # crontab(5): when both dom and dow are restricted, the match is union.
    t = parse_trigger("0 0 1 * 1")  # 1st of month OR any Monday
    # 2026-04-13 is a Monday → should match
    now = _ts(2026, 4, 12, 10, 0)
    nxt = t.next_after(now)
    assert nxt == _ts(2026, 4, 13, 0, 0)
    # 2026-05-01 is a Friday → should match because dom=1
    now2 = _ts(2026, 4, 28, 10, 0)
    nxt2 = t.next_after(now2)
    # Next match is Mon 2026-05-04? No — 2026-05-01 is Friday, matches dom=1
    assert nxt2 == _ts(2026, 5, 1, 0, 0)


def test_cron_next_advances_past_now():
    t = parse_trigger("0 9 * * *")
    # Exactly at the fire time: should return tomorrow, not today.
    now = _ts(2026, 4, 15, 9, 0)
    nxt = t.next_after(now)
    assert nxt == _ts(2026, 4, 16, 9, 0)


def test_cron_invalid_field_count():
    with pytest.raises(TriggerParseError):
        parse_trigger("0 9 * *")


def test_cron_out_of_range():
    with pytest.raises(TriggerParseError):
        parse_trigger("60 * * * *")
    with pytest.raises(TriggerParseError):
        parse_trigger("* 24 * * *")


def test_cron_bad_step():
    with pytest.raises(TriggerParseError):
        parse_trigger("*/0 * * * *")


# ─── Named schedules ─────────────────────────────────────────────────────────


def test_named_daily():
    t = parse_trigger("@daily")
    assert isinstance(t, CronTrigger)
    assert t.minutes == {0} and t.hours == {0}


def test_named_hourly():
    t = parse_trigger("@hourly")
    assert t.minutes == {0}
    assert t.hours == set(range(24))


def test_named_weekly_is_sunday():
    t = parse_trigger("@weekly")
    assert t.dows == {0}


# ─── Interval DSL ────────────────────────────────────────────────────────────


def test_every_seconds():
    now = _ts(2026, 4, 15, 10, 0)
    t = parse_trigger("every 30s", now_unix=now)
    assert isinstance(t, IntervalTrigger)
    assert t.seconds == 30
    nxt = t.next_after(now + 1)
    assert nxt == now + 30


def test_every_minutes():
    now = _ts(2026, 4, 15, 10, 0)
    t = parse_trigger("every 15 minutes", now_unix=now)
    assert t.seconds == 900


def test_every_hours():
    now = _ts(2026, 4, 15, 10, 0)
    t = parse_trigger("every 2h", now_unix=now)
    assert t.seconds == 7200


def test_interval_monotonic():
    now = _ts(2026, 4, 15, 10, 0)
    t = parse_trigger("every 60s", now_unix=now)
    fires = []
    cur = now
    for _ in range(5):
        nxt = t.next_after(cur)
        assert nxt > cur
        fires.append(nxt)
        cur = nxt
    # Should be evenly spaced.
    diffs = {fires[i + 1] - fires[i] for i in range(len(fires) - 1)}
    assert diffs == {60}


def test_every_zero_rejected():
    with pytest.raises(TriggerParseError):
        parse_trigger("every 0s")


# ─── One-shot: in / at / tomorrow / ISO ─────────────────────────────────────


def test_in_minutes():
    now = _ts(2026, 4, 15, 10, 0)
    t = parse_trigger("in 5 minutes", now_unix=now)
    assert isinstance(t, OnceTrigger)
    assert t.at_unix == now + 300
    # Fires once, then exhausted
    assert t.next_after(now) == now + 300
    assert t.next_after(now + 301) is None


def test_in_seconds():
    now = _ts(2026, 4, 15, 10, 0)
    t = parse_trigger("in 90 seconds", now_unix=now)
    assert t.at_unix == now + 90


def test_at_clock_future_today():
    now = _ts(2026, 4, 15, 8, 0)
    t = parse_trigger("at 14:30", now_unix=now)
    assert isinstance(t, OnceTrigger)
    assert t.at_unix == _ts(2026, 4, 15, 14, 30)


def test_at_clock_rolls_to_tomorrow():
    now = _ts(2026, 4, 15, 15, 0)
    t = parse_trigger("at 9am", now_unix=now)
    assert t.at_unix == _ts(2026, 4, 16, 9, 0)


def test_at_pm():
    now = _ts(2026, 4, 15, 8, 0)
    t = parse_trigger("at 9pm", now_unix=now)
    assert t.at_unix == _ts(2026, 4, 15, 21, 0)


def test_at_noon_and_midnight():
    now = _ts(2026, 4, 15, 8, 0)
    t_noon = parse_trigger("at 12pm", now_unix=now)
    assert t_noon.at_unix == _ts(2026, 4, 15, 12, 0)
    # midnight today has already passed → rolls to tomorrow
    t_mid = parse_trigger("at 12am", now_unix=now)
    assert t_mid.at_unix == _ts(2026, 4, 16, 0, 0)


def test_tomorrow_clock():
    now = _ts(2026, 4, 15, 8, 0)
    t = parse_trigger("tomorrow 9am", now_unix=now)
    assert t.at_unix == _ts(2026, 4, 16, 9, 0)


def test_iso_one_shot():
    t = parse_trigger("2026-04-20T09:00:00")
    assert isinstance(t, OnceTrigger)
    assert t.at_unix == _ts(2026, 4, 20, 9, 0)


def test_iso_with_space():
    t = parse_trigger("2026-04-20 09:00")
    assert t.at_unix == _ts(2026, 4, 20, 9, 0)


def test_once_exhausted_returns_none():
    now = _ts(2026, 4, 15, 10, 0)
    t = parse_trigger("in 1 minute", now_unix=now)
    assert t.next_after(now + 120) is None


# ─── Canonical forms ─────────────────────────────────────────────────────────


def test_canonical_cron_preserves_expr():
    t = parse_trigger("*/15 * * * 1-5")
    assert t.canonical() == "*/15 * * * 1-5"


def test_canonical_interval():
    t = parse_trigger("every 15m", now_unix=_ts(2026, 4, 15))
    assert t.canonical() == "every 900s"


def test_canonical_once_iso():
    t = parse_trigger("in 60 seconds", now_unix=_ts(2026, 4, 15, 10, 0))
    assert "T" in t.canonical()


# ─── Error paths ─────────────────────────────────────────────────────────────


def test_empty_spec():
    with pytest.raises(TriggerParseError):
        parse_trigger("")


def test_garbage_spec():
    with pytest.raises(TriggerParseError):
        parse_trigger("sometimes maybe")


def test_named_schedule_unknown():
    with pytest.raises(TriggerParseError):
        parse_trigger("@biweekly")
