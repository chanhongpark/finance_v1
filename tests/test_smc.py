"""
Unit tests for Smart Money Concepts (SMC) 4-stage algorithm (KR & US),
detector, exit logic, registry integration, and chart overlay.
"""
from __future__ import annotations

import pandas as pd

from core.algorithms import default_registry
from core.algorithms.base import Market, PriceType, SignalAction
from core.indicators import detect_htf_bos, detect_smc_setup
from core.ledger.models import Lot
from ui.components.screening_report import build_screening_daily_chart


def _make_smc_df(
    *,
    pullback_to_fvg: bool = False,
    break_ob_low: bool = False,
    high_choch_volume: bool = True,
    currency_scale: float = 1.0,
) -> pd.DataFrame:
    """
    Construct a deterministic 50-bar daily OHLCV DataFrame containing:
      - Prior major high (~130) for TP
      - Double bottom / Equal Lows (~100) at bars 14 and 24
      - Lower High (~110) at bar 29
      - Sweep bar (bar 34): bearish OB-like candle sweeping down to 97 with long lower wick, closing 101 (>100)
      - Strong bullish impulse bars (35, 36, 37) creating an FVG and breaking CHoCH (110) at bar 37
      - Trailing bars either staying above FVG (waiting_pullback), pulling into FVG (in_zone), or breaking OB low
    """
    rows = []
    base_vol = 100_000.0
    # Bars 0..33
    closes = [
        120, 124, 128, 132, 136, 140, 134, 128, 122, 117,  # 0..9  (major high at 5: 140)
        114, 110, 106, 102, 100.5, 102, 105, 108, 111, 113,  # 10..19 (first low at 14: ~100)
        111, 108, 105, 102, 100.6, 103, 106, 108, 109.5, 110.0,  # 20..29 (2nd low at 24, LH at 29)
        108.5, 106.5, 104.5, 103.0,  # 30..33 drift down
    ]
    for i, c in enumerate(closes):
        o = c + 0.5 if (i > 0 and c < closes[i - 1]) else c - 0.5
        h = max(o, c) + 0.5
        l = min(o, c) - 0.5
        if i == 5:
            h = 140.0
        elif i == 14:
            l = 100.0
        elif i == 24:
            l = 100.1
        elif i == 29:
            h = 110.0
        rows.append((o, h, l, c, base_vol))

    # Bar 34: Sweep + long lower wick + reclaim above 100.1 (bearish body => also serves as OB)
    rows.append((102.0, 102.5, 97.0, 101.0, base_vol * 1.5))

    # Bars 35..37: Bullish impulse creating FVG (bar35 high=103.5 < bar37 low=108.0) and CHoCH break (>110)
    rows.append((101.2, 103.5, 101.0, 103.2, base_vol * 1.2))
    rows.append((103.5, 108.5, 103.3, 108.2, base_vol * 1.8))
    choch_vol = base_vol * (2.2 if high_choch_volume else 0.7)
    rows.append((108.2, 113.0, 108.0, 112.5, choch_vol))

    # Trailing bars 38..40
    if break_ob_low:
        rows.append((112.0, 112.2, 105.0, 106.0, base_vol))
        rows.append((106.0, 106.2, 95.0, 96.0, base_vol))
    elif pullback_to_fvg:
        rows.append((112.5, 112.8, 109.0, 109.5, base_vol * 0.8))
        rows.append((109.5, 109.8, 105.0, 105.8, base_vol * 0.7))
    else:
        rows.append((112.5, 114.0, 111.5, 113.5, base_vol * 0.9))
        rows.append((113.5, 114.5, 112.0, 113.8, base_vol * 0.9))

    dates = pd.date_range("2026-01-01", periods=len(rows), freq="B")
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": [r[0] * currency_scale for r in rows],
            "high": [r[1] * currency_scale for r in rows],
            "low": [r[2] * currency_scale for r in rows],
            "close": [r[3] * currency_scale for r in rows],
            "volume": [r[4] for r in rows],
        }
    )


def test_smc_algorithms_registered():
    kr = default_registry.get("kr_smc")
    us = default_registry.get("us_smc")
    assert kr is not None and kr.market == Market.KR
    assert us is not None and us.market == Market.US


def test_detect_smc_waiting_pullback_and_in_zone():
    df_wait = _make_smc_df(pullback_to_fvg=False)
    pat_wait = detect_smc_setup(df_wait)
    assert pat_wait is not None
    assert pat_wait["is_pattern"] is True
    assert pat_wait["status"] == "waiting_pullback"
    assert pat_wait["equal_lows_count"] >= 2
    assert pat_wait["fvg_low"] is not None and pat_wait["fvg_high"] is not None
    assert pat_wait["stop_loss_price"] < pat_wait["ob_low"]
    assert pat_wait["target_price"] >= 140.0
    assert pat_wait["rr_ratio"] >= 2.0

    df_in = _make_smc_df(pullback_to_fvg=True)
    pat_in = detect_smc_setup(df_in, entry_zone_mode="overlap")
    assert pat_in is not None
    assert pat_in["status"] == "in_zone"

    # Default entry_zone_mode is now "ob_top"
    assert pat_wait["entry_price"] == pat_wait["ob_high"]


def test_detect_smc_invalidated_when_ob_low_broken():
    diag = {}
    df = _make_smc_df(break_ob_low=True)
    pat = detect_smc_setup(df, diag=diag)
    assert pat is None
    assert "reason" in diag


def test_smc_volume_is_score_bonus_only():
    df_high_vol = _make_smc_df(high_choch_volume=True, currency_scale=100.0)
    df_low_vol = _make_smc_df(high_choch_volume=False, currency_scale=100.0)

    algo = default_registry.require("kr_smc")
    sig_hi = algo.evaluate_entry("005930", df_high_vol, params={"budget_per_stock_krw": 1_000_000, "buy_score_threshold": 50})
    sig_lo = algo.evaluate_entry("005930", df_low_vol, params={"budget_per_stock_krw": 1_000_000, "buy_score_threshold": 50})

    assert sig_hi is not None
    assert sig_lo is not None
    assert sig_hi.price_type == PriceType.LIMIT
    assert sig_hi.action == SignalAction.BUY
    assert sig_hi.score == sig_lo.score + 10.0
    assert sig_hi.metadata["smc_pattern"]["score_grade"] in {"A", "B", "C"}
    assert "equilibrium_price" in sig_hi.metadata["smc_pattern"]


def test_smc_us_entry_and_metadata():
    df = _make_smc_df(pullback_to_fvg=False, currency_scale=1.0)
    algo = default_registry.require("us_smc")
    sig = algo.evaluate_entry("AAPL", df, params={"budget_per_stock_usd": 1_000.0})
    assert sig is not None
    assert sig.market == Market.US
    assert sig.price_type == PriceType.LIMIT
    assert "smc_pattern" in sig.metadata
    assert sig.qty is not None and sig.qty >= 1


def test_smc_evaluate_exit_sl_and_tp():
    algo = default_registry.require("kr_smc")
    lot = Lot(
        lot_id="smc-1",
        symbol="005930",
        market="KR",
        algo_id="kr_smc",
        algo_version="1.0.0",
        qty=10,
        avg_price=10_500.0,
        buy_date="2026-02-20",
        algo_state={"stop_loss_price": 9_600.0, "target_price": 13_200.0},
    )

    df_hold = pd.DataFrame({
        "date": pd.date_range("2026-02-10", periods=10, freq="B").strftime("%Y-%m-%d"),
        "open": [10_500.0] * 10, "high": [10_800.0] * 10, "low": [10_200.0] * 10, "close": [10_600.0] * 10, "volume": [10_000.0] * 10,
    })
    assert algo.evaluate_exit(lot, df_hold) is None

    df_sl = df_hold.copy()
    df_sl.loc[df_sl.index[-1], "close"] = 9_500.0
    sig_sl = algo.evaluate_exit(lot, df_sl)
    assert sig_sl is not None and sig_sl.action == SignalAction.SELL
    assert sig_sl.price_type == PriceType.MARKET
    assert "손절" in sig_sl.reason_text

    df_tp = df_hold.copy()
    df_tp.loc[df_tp.index[-1], "close"] = 13_300.0
    sig_tp = algo.evaluate_exit(lot, df_tp)
    assert sig_tp is not None and sig_tp.action == SignalAction.SELL
    assert sig_tp.price_type == PriceType.LIMIT
    assert "익절" in sig_tp.reason_text

    # US SL uses downside-buffered LIMIT (since KIS US Open API has no MARKET sell)
    us_algo = default_registry.require("us_smc")
    us_lot = Lot(
        lot_id="smc-us-1",
        symbol="AAPL",
        market="US",
        algo_id="us_smc",
        algo_version="1.0.0",
        qty=5,
        avg_price=105.0,
        buy_date="2026-02-20",
        algo_state={"stop_loss_price": 96.0, "target_price": 132.0},
    )
    df_us_sl = pd.DataFrame({
        "date": pd.date_range("2026-02-10", periods=10, freq="B").strftime("%Y-%m-%d"),
        "open": [105.0] * 10, "high": [108.0] * 10, "low": [94.0] * 10, "close": [95.0] * 10, "volume": [10_000.0] * 10,
    })
    us_sig_sl = us_algo.evaluate_exit(us_lot, df_us_sl)
    assert us_sig_sl is not None and us_sig_sl.price_type == PriceType.LIMIT
    assert us_sig_sl.price == round(95.0 * 0.99, 2)

    # Time Stop triggers after max_hold_bars trading days strictly after buy_date
    df_time = pd.DataFrame({
        "date": pd.date_range("2026-02-19", periods=35, freq="B").strftime("%Y-%m-%d"),
        "open": [10_500.0] * 35, "high": [10_800.0] * 35, "low": [10_200.0] * 35, "close": [10_600.0] * 35, "volume": [10_000.0] * 35,
    })
    sig_time = algo.evaluate_exit(lot, df_time, params={"max_hold_bars": 30})
    assert sig_time is not None and sig_time.action == SignalAction.SELL
    assert sig_time.price_type == PriceType.MARKET
    assert "시간 손절" in sig_time.reason_text

    # Hard Stop triggers on intraday flash-crash low (<= stop_loss * 0.97) even when close is above SL
    df_hard = df_hold.copy()
    df_hard.loc[df_hard.index[-1], "low"] = 9_200.0  # <= 9,600 * 0.97 = 9,312
    df_hard.loc[df_hard.index[-1], "close"] = 9_900.0
    sig_hard = algo.evaluate_exit(lot, df_hard)
    assert sig_hard is not None and sig_hard.price_type == PriceType.MARKET
    assert "하드 스탑" in sig_hard.reason_text

    # Break-even Stop triggers when high previously reached >= 60% of target gain and price returns to avg_price
    df_be = df_hold.copy()
    # df_hold index[-2] is 2026-02-20 (buy_date), index[-1] is 2026-02-23
    # avg=10,500, target=13,200 => 60% trigger = 10,500 + 2,700 * 0.6 = 12,120
    df_be.loc[df_be.index[-2], "high"] = 12_200.0
    df_be.loc[df_be.index[-1], "close"] = 10_450.0
    sig_be = algo.evaluate_exit(lot, df_be)
    assert sig_be is not None and sig_be.price_type == PriceType.MARKET
    assert "본전 스탑" in sig_be.reason_text


def test_smc_invalidation_by_intraday_low_and_first_mitigation():
    # Intraday wick breaks SL (close stays above ob_low) -> must still invalidate
    df_wick_sl = _make_smc_df(pullback_to_fvg=False)
    df_wick_sl.loc[df_wick_sl.index[-1], "low"] = 95.0
    diag = {}
    assert detect_smc_setup(df_wick_sl, diag=diag) is None
    assert "이탈" in diag.get("reason", "")

    # Double-tap / already mitigated on bar before curr_idx -> must reject
    df_mitigated = _make_smc_df(pullback_to_fvg=False)
    df_mitigated.loc[df_mitigated.index[-2], "low"] = 105.5
    diag2 = {}
    assert detect_smc_setup(df_mitigated, entry_zone_mode="overlap", diag=diag2) is None
    assert "Mitigated" in diag2.get("reason", "")


def test_smc_filters_fake_overnight_gap_fvg():
    df = _make_smc_df(pullback_to_fvg=False)
    # Turn bars 36 and 37 into tiny-body overnight jump gaps -> no valid FVG remains
    df.loc[36, "open"] = 108.0
    df.loc[36, "high"] = 108.5
    df.loc[36, "low"] = 107.8
    df.loc[36, "close"] = 108.2
    df.loc[37, "open"] = 112.2
    df.loc[37, "high"] = 113.0
    df.loc[37, "low"] = 112.0
    df.loc[37, "close"] = 112.5
    diag = {}
    assert detect_smc_setup(df, require_fvg=True, max_gap_ratio=0.02, diag=diag) is None
    assert "FVG" in diag.get("reason", "")


def test_smc_krx_tick_rounding_and_liquidity_filter():
    algo = default_registry.require("kr_smc")
    assert algo._round_price(10_503.4) == 10_500.0
    assert algo._round_price(35_124.0) == 35_100.0
    assert algo._round_price(1_234.7) == 1_235.0

    df = _make_smc_df(pullback_to_fvg=False, currency_scale=100.0)
    diag = {}
    # 20-day avg trading value here is ~100k * 10,500 ≈ 1.05B KRW, so 10B filter must reject
    assert detect_smc_setup(df, min_trading_value=10_000_000_000.0, diag=diag) is None
    assert "거래대금" in diag.get("reason", "")


def test_smc_skips_broken_upper_fvg():
    df = _make_smc_df(pullback_to_fvg=False)
    # Break the upper FVG (bar 37: bar36 high=108.5 ~ bar38 low=111.5) by closing below 108.5 on the last bar
    # while staying well above OB low (97.0) and lower FVG (bar36: 103.5 ~ 108.0).
    df.loc[df.index[-1], "open"] = 109.0
    df.loc[df.index[-1], "high"] = 109.2
    df.loc[df.index[-1], "low"] = 107.8
    df.loc[df.index[-1], "close"] = 108.0
    pat = detect_smc_setup(df)
    assert pat is not None
    # Upper FVG (108.5~111.5) was skipped; intact lower FVG (103.5~108.0) is selected instead
    assert pat["fvg_low"] < 108.5
    assert pat["entry_price"] == pat["ob_high"]


def test_smc_chart_overlay_renders():
    df = _make_smc_df(pullback_to_fvg=False, currency_scale=100.0)
    pat = detect_smc_setup(df)
    assert pat is not None
    pat["htf_bos"] = {
        "state": "bearish",
        "bos_date": "2026-02-20",
        "bos_level": 9_800.0,
        "bars_ago": 1,
        "is_recent": True,
        "weeks_count": 20,
    }
    fig = build_screening_daily_chart(df, "KR", smc_pattern=pat)
    assert fig is not None
    # OB and FVG shapes added
    assert len(fig.layout.shapes) >= 2
    assert any("주봉 하락 BOS" in str(a.text) for a in (fig.layout.annotations or []))


def _make_weekly_bos_df(direction: str = "bearish") -> pd.DataFrame:
    """Create 20 weeks (100 business days) ending in a clear weekly bearish or bullish BOS."""
    if direction == "bearish":
        # Rally -> swing low ~100 at week 6 -> bounce to 125 at week 10 -> breakdown below 100 in last 2 weeks
        weekly_closes = [110, 115, 120, 112, 106, 102, 100, 105, 112, 120, 125, 118, 110, 104, 101, 95, 92]
    else:
        # Decline -> swing high ~120 at week 6 -> dip to 95 at week 10 -> breakout above 120 in last 2 weeks
        weekly_closes = [110, 105, 100, 108, 114, 118, 120, 114, 107, 100, 95, 102, 110, 116, 119, 124, 128]
    rows = []
    for wc in weekly_closes:
        for _ in range(5):
            rows.append((wc - 0.5, wc + 1.5, wc - 1.5, wc, 100_000.0))
    dates = pd.date_range("2026-01-05", periods=len(rows), freq="B")
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": [r[0] for r in rows],
        "high": [r[1] for r in rows],
        "low": [r[2] for r in rows],
        "close": [r[3] for r in rows],
        "volume": [r[4] for r in rows],
    })


def test_detect_htf_bos_bearish_bullish_and_insufficient():
    short_df = _make_smc_df(pullback_to_fvg=False).head(20)
    res_short = detect_htf_bos(short_df)
    assert res_short["state"] == "insufficient"
    assert res_short["is_recent"] is False

    df_bear = _make_weekly_bos_df("bearish")
    res_bear = detect_htf_bos(df_bear, swing_order=2)
    assert res_bear["state"] == "bearish"
    assert res_bear["is_recent"] is True
    assert res_bear["bos_level"] is not None

    df_bull = _make_weekly_bos_df("bullish")
    res_bull = detect_htf_bos(df_bull, swing_order=2)
    assert res_bull["state"] == "bullish"
    assert res_bull["is_recent"] is True
    assert res_bull["bos_level"] is not None


def test_smc_htf_bos_penalty_and_warning():
    # Prepend 60 business days (12 weeks) forming a higher swing low (~130) above the _make_smc_df levels (~100)
    # so the weekly series shows a recent bearish BOS while the daily tail keeps the exact SMC setup.
    tail = _make_smc_df(pullback_to_fvg=False, currency_scale=100.0)
    pre_closes = [
        160, 155, 150, 145, 140, 136, 134, 132, 131, 130,
        132, 136, 142, 148, 154, 158, 162, 165, 160, 155,
        150, 145, 140, 136, 133, 131, 130, 134, 140, 146,
        150, 154, 152, 148, 144, 140, 136, 132, 128, 125,
    ]
    pre_rows = [(c * 100.0, (c + 1.0) * 100.0, (c - 1.0) * 100.0, c * 100.0, 100_000.0) for c in pre_closes]
    tail_start = pd.to_datetime(tail["date"].iloc[0])
    pre_dates = pd.bdate_range(end=tail_start - pd.offsets.BDay(1), periods=len(pre_rows))
    pre_df = pd.DataFrame({
        "date": pre_dates.strftime("%Y-%m-%d"),
        "open": [r[0] for r in pre_rows],
        "high": [r[1] for r in pre_rows],
        "low": [r[2] for r in pre_rows],
        "close": [r[3] for r in pre_rows],
        "volume": [r[4] for r in pre_rows],
    })
    df = pd.concat([pre_df, tail], ignore_index=True)

    htf = detect_htf_bos(df, swing_order=2)
    assert htf["state"] == "bearish" and htf["is_recent"] is True

    algo = default_registry.require("kr_smc")
    sig_pen = algo.evaluate_entry(
        "005930", df,
        params={"budget_per_stock_krw": 1_000_000, "buy_score_threshold": 40, "htf_bos_penalty": 10},
    )
    sig_zero = algo.evaluate_entry(
        "005930", df,
        params={"budget_per_stock_krw": 1_000_000, "buy_score_threshold": 40, "htf_bos_penalty": 0},
    )
    assert sig_pen is not None and sig_zero is not None
    assert sig_pen.score == sig_zero.score - 10.0
    assert "주봉 하락 BOS" in sig_pen.reason_text
    assert any(c.name == "주봉 BOS(상위 추세)" and "하락 BOS" in str(c.value) for c in sig_pen.conditions)


def test_detect_smc_atr_stop_loss_buffer():
    df = _make_smc_df(pullback_to_fvg=False)
    pat_pct = detect_smc_setup(df, sl_atr_mult=0.0, sl_buffer_pct=0.005)
    pat_atr = detect_smc_setup(df, sl_atr_mult=0.5, atr_period=14)
    assert pat_pct is not None and pat_atr is not None
    assert pat_pct["sl_buffer_mode"] == "pct"
    assert pat_atr["sl_buffer_mode"] == "atr_0.50x"
    assert pat_atr["ob_atr"] > 0
    assert pat_atr["stop_loss_price"] < pat_atr["ob_low"]
    # ATR buffer is wider than 0.5% on this synthetic series (ob_low=97, range~2-5)
    assert pat_atr["stop_loss_price"] < pat_pct["stop_loss_price"]


def test_smc_partial_tp_and_atr_trailing_stop():
    algo = default_registry.require("kr_smc")
    lot = Lot(
        lot_id="smc-trail-1",
        symbol="005930",
        market="KR",
        algo_id="kr_smc",
        algo_version="1.0.0",
        qty=10,
        avg_price=10_000.0,
        buy_date="2026-02-10",
        algo_state={"stop_loss_price": 9_500.0, "target_price": 12_000.0},
    )
    dates = pd.date_range("2026-02-01", periods=20, freq="B").strftime("%Y-%m-%d")
    df_tp = pd.DataFrame({
        "date": dates,
        "open": [10_200.0] * 19 + [12_000.0],
        "high": [10_500.0] * 19 + [12_200.0],
        "low": [10_000.0] * 19 + [11_900.0],
        "close": [10_300.0] * 19 + [12_100.0],
        "volume": [10_000.0] * 20,
    })

    # 1st target hit with default partial_tp_ratio=0.5 -> sells 5 of 10 and sets next_exit_stage=1
    sig_partial = algo.evaluate_exit(lot, df_tp)
    assert sig_partial is not None
    assert sig_partial.action == SignalAction.SELL
    assert sig_partial.qty == 5
    assert sig_partial.qty_ratio == 0.5
    assert sig_partial.metadata.get("next_exit_stage") == 1
    assert "1차 분할 익절" in sig_partial.reason_text

    # Single-share lot or partial_tp_ratio=1.0 -> full exit without next_exit_stage
    lot_one = Lot(
        lot_id="smc-trail-one",
        symbol="005930",
        market="KR",
        algo_id="kr_smc",
        algo_version="1.0.0",
        qty=1,
        avg_price=10_000.0,
        buy_date="2026-02-10",
        algo_state={"stop_loss_price": 9_500.0, "target_price": 12_000.0},
    )
    sig_full = algo.evaluate_exit(lot_one, df_tp)
    assert sig_full is not None and sig_full.qty == 1 and sig_full.qty_ratio == 1.0
    assert "next_exit_stage" not in sig_full.metadata

    # After 1st partial TP (exit_stage=1), simulate rally to 15,000 then pullback triggering ATR trailing stop
    lot_stage1 = Lot(
        lot_id="smc-trail-1",
        symbol="005930",
        market="KR",
        algo_id="kr_smc",
        algo_version="1.0.0",
        qty=5,
        avg_price=10_000.0,
        buy_date="2026-02-10",
        algo_state={"stop_loss_price": 9_500.0, "target_price": 12_000.0, "exit_stage": 1},
    )
    df_trail = pd.DataFrame({
        "date": dates,
        "open": [10_200.0] * 17 + [14_000.0, 14_800.0, 13_500.0],
        "high": [10_500.0] * 17 + [14_300.0, 15_000.0, 13_600.0],
        "low": [10_000.0] * 17 + [13_800.0, 14_500.0, 13_000.0],
        "close": [10_300.0] * 17 + [14_100.0, 14_700.0, 13_100.0],
        "volume": [10_000.0] * 20,
    })
    sig_trail = algo.evaluate_exit(lot_stage1, df_trail, params={"trailing_atr_mult": 2.0})
    assert sig_trail is not None
    assert sig_trail.qty == 5 and sig_trail.qty_ratio == 1.0
    assert sig_trail.price_type == PriceType.MARKET
    assert "ATR 트레일링 스탑" in sig_trail.reason_text

    # When price stays well above trail stop, keep holding (even past max_hold_bars since exit_stage >= 1)
    df_hold_high = df_trail.copy()
    df_hold_high.loc[df_hold_high.index[-1], ["open", "high", "low", "close"]] = [14_700.0, 14_950.0, 14_600.0, 14_800.0]
    assert algo.evaluate_exit(lot_stage1, df_hold_high, params={"trailing_atr_mult": 2.0, "max_hold_bars": 5}) is None
