"""
KR / US market calendar, timezone, and US Daylight Saving Time utilities (R10).
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
import logging
from typing import FrozenSet, Optional, Set
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

try:
    import holidays as _holidays_lib
except ImportError:  # pragma: no cover - fallback when holidays is not installed
    _holidays_lib = None
    logger.warning(
        "The 'holidays' package is not installed; falling back to minimal fixed holiday dates. "
        "Run `pip install -r requirements.txt` for accurate KR/US market holiday calendars."
    )

KST = ZoneInfo("Asia/Seoul")
US_EASTERN = ZoneInfo("America/New_York")

# Fixed fallback holidays (used when `holidays` package is unavailable)
KR_FIXED_MONTH_DAY: Set[tuple[int, int]] = {
    (1, 1),   # 신정
    (3, 1),   # 삼일절
    (5, 1),   # 근로자의 날 (증시 휴장)
    (5, 5),   # 어린이날
    (6, 6),   # 현충일
    (8, 15),  # 광복절
    (10, 3),  # 개천절
    (10, 9),  # 한글날
    (12, 25), # 성탄절
    (12, 31), # 연말 휴장
}

US_FIXED_MONTH_DAY: Set[tuple[int, int]] = {
    (1, 1),   # New Year's Day
    (6, 19),  # Juneteenth
    (7, 4),   # Independence Day
    (12, 25), # Christmas Day
}


@lru_cache(maxsize=32)
def _krx_holidays_for_year(year: int) -> FrozenSet[date]:
    # KRX is always closed on Labor Day (May 1) and Year-End Closing Day (Dec 31)
    days: Set[date] = {date(year, 5, 1), date(year, 12, 31)}
    if _holidays_lib is not None:
        kr = _holidays_lib.country_holidays("KR", years=year)
        for d in kr.keys():
            # Constitution Day (Jul 17) was not a public/KRX holiday during 2008-2025
            if 2008 <= year <= 2025 and (d.month, d.day) == (7, 17):
                continue
            days.add(d)
    else:
        for m, day in KR_FIXED_MONTH_DAY:
            days.add(date(year, m, day))
    return frozenset(days)


@lru_cache(maxsize=32)
def _nyse_holidays_for_year(year: int) -> FrozenSet[date]:
    days: Set[date] = set()
    if _holidays_lib is not None:
        nyse = _holidays_lib.financial_holidays("NYSE", years=year)
        days.update(nyse.keys())
    else:
        for m, day in US_FIXED_MONTH_DAY:
            days.add(date(year, m, day))
    return frozenset(days)


def now_kst() -> datetime:
    return datetime.now(KST)


def now_us_eastern() -> datetime:
    return datetime.now(US_EASTERN)


def is_us_dst(dt: Optional[datetime] = None) -> bool:
    """Return True if US Eastern Time is currently observing Daylight Saving Time (EDT)."""
    target = (dt or now_us_eastern()).astimezone(US_EASTERN)
    dst_offset = target.dst()
    return bool(dst_offset and dst_offset.total_seconds() > 0)


def is_kr_market_holiday(d: Optional[date] = None, extra_holidays: Optional[Set[str]] = None) -> bool:
    target = d or now_kst().date()
    if target.weekday() >= 5:
        return True
    if target in _krx_holidays_for_year(target.year):
        return True
    if extra_holidays and target.strftime("%Y-%m-%d") in extra_holidays:
        return True
    return False


def is_us_market_holiday(d: Optional[date] = None, extra_holidays: Optional[Set[str]] = None) -> bool:
    target = d or now_us_eastern().date()
    if target.weekday() >= 5:
        return True
    if target in _nyse_holidays_for_year(target.year):
        return True
    if extra_holidays and target.strftime("%Y-%m-%d") in extra_holidays:
        return True
    return False


def is_kr_regular_session_open(dt: Optional[datetime] = None) -> bool:
    kst_dt = market_now("KR", dt)
    if is_kr_market_holiday(kst_dt.date()):
        return False
    return time(9, 0) <= kst_dt.time() <= time(15, 30)


def kr_after_hours_phase(dt: Optional[datetime] = None) -> Optional[str]:
    """
    Return the active KR after-hours trading phase on a KRX trading day:
    - 'AFTER_CLOSE': 15:40 <= t < 16:00 KST (장후 시간외 종가 접수/체결)
    - 'AFTER_MARKET': 16:00 <= t <= 20:00 KST (KRX 애프터마켓, 기존 시간외단일가 폐지 대체)
    - None: regular session (09:00~15:30), 15:30~15:40 gap, pre-market, after 20:00, or holiday.
    """
    kst_dt = market_now("KR", dt)
    if is_kr_market_holiday(kst_dt.date()):
        return None
    t = kst_dt.time()
    if time(15, 40) <= t < time(16, 0):
        return "AFTER_CLOSE"
    if time(16, 0) <= t < time(20, 0):
        return "AFTER_MARKET"
    return None


def is_us_regular_session_open(dt: Optional[datetime] = None) -> bool:
    et_dt = market_now("US", dt)
    if is_us_market_holiday(et_dt.date()):
        return False
    return time(9, 30) <= et_dt.time() <= time(16, 0)


def us_daytime_phase(dt: Optional[datetime] = None) -> Optional[str]:
    """
    Return 'DAYTIME' during KIS US daytime trading hours on a US trading day, else None.
    US daytime trading runs 20:00 ET (prev day) ~ 04:00 ET (session day), which equals:
    - KST 10:00 ~ 18:00 during US Standard Time (EST)
    - KST 09:00 ~ 17:00 during US Daylight Saving Time (EDT)
    """
    et_dt = market_now("US", dt)
    t = et_dt.time()
    if t >= time(20, 0):
        session_date = et_dt.date() + timedelta(days=1)
    elif t < time(4, 0):
        session_date = et_dt.date()
    else:
        return None
    if is_us_market_holiday(session_date):
        return None
    return "DAYTIME"


def market_now(market: str, dt: Optional[datetime] = None) -> datetime:
    """Return `dt` (or current time) converted to the market's local timezone.
    Naive datetimes are interpreted in the host's local timezone before conversion.
    """
    tz = US_EASTERN if market.upper() == "US" else KST
    if dt is None:
        return datetime.now(tz)
    if dt.tzinfo is None:
        return dt.astimezone().astimezone(tz)
    return dt.astimezone(tz)


def is_market_regular_session_open(
    market: str,
    dt: Optional[datetime] = None,
    extra_holidays: Optional[Set[str]] = None,
) -> bool:
    """Return True if the given market's regular trading session is currently open."""
    mkt = market.upper()
    local_dt = market_now(mkt, dt)
    if mkt == "US":
        if is_us_market_holiday(local_dt.date(), extra_holidays=extra_holidays):
            return False
        return time(9, 30) <= local_dt.time() <= time(16, 0)
    if is_kr_market_holiday(local_dt.date(), extra_holidays=extra_holidays):
        return False
    return time(9, 0) <= local_dt.time() <= time(15, 30)


def regular_session_bounds(market: str) -> tuple[time, time]:
    """Return (open, close) local times of the market's regular session."""
    return (time(9, 30), time(16, 0)) if market.upper() == "US" else (time(9, 0), time(15, 30))


def regular_session_elapsed_minutes(
    market: str,
    dt: Optional[datetime] = None,
    extra_holidays: Optional[Set[str]] = None,
) -> Optional[tuple[float, float]]:
    """
    Return `(elapsed_minutes, total_minutes)` of the in-progress regular session, or None when the
    regular session is not open (pre-market, after close, weekend, holiday).
    """
    mkt = market.upper()
    if not is_market_regular_session_open(mkt, dt=dt, extra_holidays=extra_holidays):
        return None
    local_dt = market_now(mkt, dt)
    open_t, close_t = regular_session_bounds(mkt)
    day = local_dt.date()
    start = datetime.combine(day, open_t, tzinfo=local_dt.tzinfo)
    end = datetime.combine(day, close_t, tzinfo=local_dt.tzinfo)
    total = (end - start).total_seconds() / 60.0
    elapsed = min(total, max(0.0, (local_dt - start).total_seconds() / 60.0))
    return elapsed, total


def last_closed_session(
    market: str,
    dt: Optional[datetime] = None,
    extra_holidays: Optional[Set[str]] = None,
) -> date:
    """
    Return the date (in the market's own timezone) of the most recently completed regular session.
    Before/during a trading session, returns the previous trading day so incomplete intraday bars
    are never cached to disk as final daily candles.
    """
    mkt = market.upper()
    local_dt = market_now(mkt, dt)
    close_time = time(16, 0) if mkt == "US" else time(15, 30)
    is_holiday_fn = is_us_market_holiday if mkt == "US" else is_kr_market_holiday

    d = local_dt.date()
    if not is_holiday_fn(d, extra_holidays=extra_holidays) and local_dt.time() > close_time:
        return d

    d -= timedelta(days=1)
    while is_holiday_fn(d, extra_holidays=extra_holidays):
        d -= timedelta(days=1)
    return d
