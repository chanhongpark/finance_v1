"""Tests for all 4 registered algorithms (KR 3 + US 1), conditions, and R14 latest-version exit."""
from datetime import date, timedelta

import pandas as pd

from core.algorithms import (
    AlgorithmRegistry,
    KRMonthlyTrendAlgorithm,
    Market,
    default_registry,
)
from core.data.fundamentals import FundamentalSnapshot
from core.ledger.models import Lot

# Fundamentals satisfying 3-up (revenue, operating income, cash DPS all increased)
THREE_UP_OK = FundamentalSnapshot(
    symbol="005930", fiscal_year=2025,
    revenue=300.0, prev_revenue=280.0,
    op_income=40.0, prev_op_income=30.0,
    net_income=30.0, prev_net_income=25.0,
    dps=1500.0, prev_dps=1400.0,
)


def test_registry_has_kr_3_and_us_4_algorithms() -> None:
    all_ids = {a.id for a in default_registry.list_all()}
    assert all_ids == {
        "kr_monthly_trend",
        "kr_cup_and_handle",
        "kr_fujimoto_126",
        "kr_smc",
        "us_monthly_trend",
        "us_cup_and_handle",
        "us_fujimoto_126",
        "us_infinite_buying",
        "us_smc",
    }
    kr_ids = {a.id for a in default_registry.list_all(market=Market.KR)}
    us_ids = {a.id for a in default_registry.list_all(market=Market.US)}
    assert kr_ids == {"kr_monthly_trend", "kr_cup_and_handle", "kr_fujimoto_126", "kr_smc"}
    assert us_ids == {
        "us_monthly_trend",
        "us_cup_and_handle",
        "us_fujimoto_126",
        "us_infinite_buying",
        "us_smc",
    }


def test_kr_monthly_trend_golden_cross_and_latest_version_exit_r14() -> None:
    # 12 monthly bars: 10 bars around 10,000, month 11 at 9,800 (below SMA), month 12 breaks out to 10,600
    closes = [10_000] * 10 + [9_800, 10_600]
    dates = [f"2025-{m:02d}-28" for m in range(1, 13)]
    monthly_df = pd.DataFrame(
        {"date": dates, "open": closes, "high": closes, "low": closes, "close": closes, "volume": [1000] * 11 + [1500]}
    )

    algo = default_registry.require("kr_monthly_trend")
    sig = algo.evaluate_entry("005930", monthly_df, extra={"monthly_df": monthly_df})
    assert sig is not None
    assert sig.action.value == "BUY"
    assert len(sig.conditions) >= 3
    assert all(c.passed for c in sig.conditions)

    # R14: Lot bought under v1.0.0 is evaluated by latest v2.0.0 registered instance
    class UpgradedMonthlyTrend(KRMonthlyTrendAlgorithm):
        version = "2.0.0"

    local_reg = AlgorithmRegistry()
    local_reg.register(UpgradedMonthlyTrend)

    old_lot = Lot(
        lot_id="lot_old",
        symbol="005930",
        market="KR",
        algo_id="kr_monthly_trend",
        algo_version="1.0.0",
        buy_date="2025-12-28",
        qty=10,
        avg_price=10_600.0,
    )
    # Price drops -8% -> triggers emergency stop loss under latest v2.0.0
    drop_df = pd.DataFrame(
        [{"date": "2026-01-10", "open": 9_800, "high": 9_800, "low": 9_700, "close": 9_700, "volume": 1000}]
    )
    latest_algo = local_reg.require(old_lot.algo_id)
    exit_sig = latest_algo.evaluate_exit(old_lot, drop_df)
    assert exit_sig is not None
    assert exit_sig.action.value == "SELL"
    assert exit_sig.algo_version == "2.0.0"


def test_kr_fujimoto_126_split_entry_and_exit_stages() -> None:
    algo = default_registry.require("kr_fujimoto_126")
    # Build 30-bar series where RSI drops below 30 then rebounds above 30
    base = date(2026, 9, 1)
    prices = [10000 - i * 250 for i in range(28)] + [3000, 3400]
    rows = [
        {"date": (base + timedelta(days=i)).strftime("%Y-%m-%d"), "open": p, "high": p + 50, "low": p - 50, "close": p, "volume": 1000}
        for i, p in enumerate(prices)
    ]
    df = pd.DataFrame(rows)

    # Fail-closed 3-up gate: technical signal alone (no fundamentals) never enters
    assert algo.evaluate_entry("005930", df) is None

    sig1 = algo.evaluate_entry("005930", df, extra={"fundamentals": THREE_UP_OK})
    assert sig1 is not None
    assert sig1.action.value == "BUY"
    assert sig1.metadata["next_entry_stage"] == 1
    assert any(c.name.startswith("3증") and c.passed for c in sig1.conditions)

    # Emergency stop-loss exit on a held lot
    lot = Lot("l_fuj", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-09-30", qty=9, avg_price=4000.0, algo_state={"entry_stage": 1, "exit_stage": 0})
    exit_sig = algo.evaluate_exit(lot, df)
    assert exit_sig is not None
    assert exit_sig.action.value == "SELL"
    assert exit_sig.qty == 9
    assert exit_sig.metadata["next_exit_stage"] == 3


def _fujimoto_df(prices):
    base = date(2026, 6, 1)
    return pd.DataFrame(
        [
            {"date": (base + timedelta(days=i)).strftime("%Y-%m-%d"), "open": p, "high": p + 50, "low": p - 50, "close": p, "volume": 1000}
            for i, p in enumerate(prices)
        ]
    )


def test_kr_fujimoto_126_cloud_exit_only_after_stage3_entry() -> None:
    algo = default_registry.require("kr_fujimoto_126")
    # Long downtrend then small rebound: price stays well below cloud_bottom, MACD hist turning positive
    df = _fujimoto_df([20000 - i * 100 for i in range(80)] + [12100, 12150])

    # Stage 1 lot entered below the cloud (as Stage 1 always is) -> no cloud-bottom exit, no stop loss
    stage1_lot = Lot("l_s1", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20", qty=9, avg_price=12100.0, algo_state={"entry_stage": 1, "exit_stage": 0})
    assert algo.evaluate_exit(stage1_lot, df) is None

    stage2_lot = Lot("l_s2", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20", qty=9, avg_price=12100.0, algo_state={"entry_stage": 2, "exit_stage": 0})
    assert algo.evaluate_exit(stage2_lot, df) is None

    # After Stage 3 (cloud breakout) entry, falling below cloud_bottom ends the trend -> full exit
    stage3_lot = Lot("l_s3", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20", qty=9, avg_price=12100.0, algo_state={"entry_stage": 3, "exit_stage": 0})
    sig = algo.evaluate_exit(stage3_lot, df)
    assert sig is not None
    assert sig.action.value == "SELL"
    assert sig.qty == 9
    assert sig.metadata["next_exit_stage"] == 3
    assert "구름대 하단" in sig.reason_text

    # US variant inherits the same gating
    us_algo = default_registry.require("us_fujimoto_126")
    us_lot = Lot("l_us_s1", "NVDA", "US", "us_fujimoto_126", "1.0.0", "2026-08-20", qty=9, avg_price=12100.0, algo_state={"entry_stage": 1, "exit_stage": 0})
    assert us_algo.evaluate_exit(us_lot, df) is None


def test_kr_fujimoto_126_macd_negative_fallback_only_after_stage2_entry() -> None:
    algo = default_registry.require("kr_fujimoto_126")
    # Rebound pushes MACD hist positive, then a pullback: hist crossed below 0 one bar ago and stays negative now
    df = _fujimoto_df(
        [20000 - i * 100 for i in range(80)]
        + [12100, 12300, 12500, 12700, 12600, 12400, 12200, 12000, 11800, 11600, 11500, 11450, 11420]
    )

    stage1_lot = Lot("l_m1", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20", qty=9, avg_price=11500.0, algo_state={"entry_stage": 1, "exit_stage": 0})
    assert algo.evaluate_exit(stage1_lot, df) is None

    stage2_lot = Lot("l_m2", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20", qty=9, avg_price=11500.0, algo_state={"entry_stage": 2, "exit_stage": 0})
    sig = algo.evaluate_exit(stage2_lot, df)
    assert sig is not None
    # Stage 2 holds 3 cumulative units (1+2); Exit 2 clears all remaining units (full exit)
    assert sig.qty == 9
    assert sig.qty_ratio == 1.0
    assert sig.metadata["next_exit_stage"] == 3

    # A fresh MACD cross-down still triggers exit at Stage 1 (clearing the single 1-unit entry in full)
    cross_df = df.iloc[:-1].reset_index(drop=True)
    sig_cross = algo.evaluate_exit(stage1_lot, cross_df)
    assert sig_cross is not None
    assert sig_cross.qty == 9
    assert sig_cross.qty_ratio == 1.0
    assert sig_cross.metadata["next_exit_stage"] == 3


def test_kr_fujimoto_126_kijun_exit_after_stage2_exit() -> None:
    from core.indicators import calculate_technical_indicators

    algo = default_registry.require("kr_fujimoto_126")
    # Strong uptrend followed by a mild pullback: price drops below kijun_sen while staying well above cloud_bottom
    prices = [10000 + i * 20 for i in range(60)] + [11200 + i * 150 for i in range(20)] + [14000, 13600, 13200, 12900, 12600]
    df = _fujimoto_df(prices)
    ind = calculate_technical_indicators(df, min_bars=5)
    assert ind is not None
    last = ind.iloc[-1]
    assert float(last["close"]) < float(last["kijun_sen"])
    assert float(last["close"]) > float(last["cloud_bottom"])

    # After Exit 2, breaking below kijun_sen triggers a full Exit 3 even while profitable & above cloud_bottom
    lot_exit2 = Lot(
        "l_kj2", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=6, avg_price=11000.0, algo_state={"entry_stage": 3, "exit_stage": 2},
    )
    sig = algo.evaluate_exit(lot_exit2, df)
    assert sig is not None
    assert sig.action.value == "SELL"
    assert sig.qty == 6
    assert sig.metadata["next_exit_stage"] == 3
    assert "기준선" in sig.reason_text

    # Before Exit 2, the kijun_sen Exit 3 rule does not fire (only Exit 2 MACD may fire)
    lot_exit1 = Lot(
        "l_kj1", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=8, avg_price=11000.0, algo_state={"entry_stage": 3, "exit_stage": 1},
    )
    sig_exit1 = algo.evaluate_exit(lot_exit1, df)
    assert sig_exit1 is None or sig_exit1.metadata["next_exit_stage"] != 3

    # Can be disabled via param
    assert algo.evaluate_exit(lot_exit2, df, params={"exit3_kijun_break": False}) is None

    # US variant inherits the same rule
    us_algo = default_registry.require("us_fujimoto_126")
    us_lot = Lot(
        "l_us_kj2", "NVDA", "US", "us_fujimoto_126", "1.0.0", "2026-08-20",
        qty=6, avg_price=11000.0, algo_state={"entry_stage": 3, "exit_stage": 2},
    )
    us_sig = us_algo.evaluate_exit(us_lot, df)
    assert us_sig is not None and us_sig.metadata["next_exit_stage"] == 3


def test_kr_fujimoto_126_small_qty_full_exit() -> None:
    algo = default_registry.require("kr_fujimoto_126")
    # Uptrend then pullback: stays above cloud_bottom while MACD hist turns negative (triggers Exit 2)
    df = _fujimoto_df(
        [10000 + i * 20 for i in range(60)]
        + [11200 + i * 150 for i in range(20)]
        + [14000, 13600, 13200, 12900, 12600]
    )

    # Stage 3, exit_stage=1 (ratio=2/8=0.25): qty=2 -> round(0.5)=0 -> full exit (2 shares, stage 3)
    small_lot = Lot(
        "l_sm2", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=2, avg_price=12600.0, algo_state={"entry_stage": 3, "exit_stage": 1},
    )
    sig_small = algo.evaluate_exit(small_lot, df)
    assert sig_small is not None
    assert sig_small.qty == 2
    assert sig_small.qty_ratio == 1.0
    assert sig_small.metadata["next_exit_stage"] == 3
    assert "소량 보유 전량 청산" in sig_small.reason_text

    # Stage 3, exit_stage=1 (ratio=2/8=0.25): qty=4 -> round(1.0)=1 -> normal split exit (1 share, stage 2)
    normal_lot = Lot(
        "l_nm4", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=4, avg_price=12600.0, algo_state={"entry_stage": 3, "exit_stage": 1},
    )
    sig_normal = algo.evaluate_exit(normal_lot, df)
    assert sig_normal is not None
    assert sig_normal.qty == 1
    assert sig_normal.qty_ratio == 0.25
    assert sig_normal.metadata["next_exit_stage"] == 2

    # Stage 3, exit_stage=0 (ratio=3/9): qty=1 -> round(0.33)=0 -> full exit (1 share, stage 3)
    one_lot = Lot(
        "l_sm1", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=1, avg_price=12600.0, algo_state={"entry_stage": 3, "exit_stage": 0},
    )
    sig_one = algo.evaluate_exit(one_lot, df)
    assert sig_one is not None
    assert sig_one.qty == 1
    assert sig_one.qty_ratio == 1.0
    assert sig_one.metadata["next_exit_stage"] == 3


def test_kr_fujimoto_126_stage2_exit_filters_and_tighter_stop() -> None:
    algo = default_registry.require("kr_fujimoto_126")

    # 1) Stage 2 uses tighter default stop loss (-3.5%) while Stage 1/3 keep -5%
    df_drop = _fujimoto_df([10000] * 40 + [9900, 9800, 9700, 9600])  # -4% vs avg_price=10000, MACD already < 0
    lot_s2 = Lot(
        "l_st2", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=3, avg_price=10000.0, algo_state={"entry_stage": 2, "exit_stage": 0},
    )
    sig_s2 = algo.evaluate_exit(lot_s2, df_drop)
    assert sig_s2 is not None
    assert sig_s2.metadata["next_exit_stage"] == 3
    assert "비상 손절" in sig_s2.reason_text

    lot_s1 = Lot(
        "l_st1", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=9, avg_price=10000.0, algo_state={"entry_stage": 1, "exit_stage": 0},
    )
    assert algo.evaluate_exit(lot_s1, df_drop) is None

    # 2) Exit 1 (RSI >= 70 drop) requires >= +3% profit so Stage 3 is not prematurely blocked
    from core.indicators import calculate_technical_indicators
    df_rsi = _fujimoto_df([10000 + i * 20 for i in range(40)] + [10800 + i * 200 for i in range(10)] + [11900])
    ind_rsi = calculate_technical_indicators(df_rsi, min_bars=5)
    assert ind_rsi is not None
    assert float(ind_rsi["rsi14"].tail(6).iloc[:-1].max()) >= 70.0
    assert float(ind_rsi["rsi14"].iloc[-1]) < 70.0
    curr_rsi_price = float(ind_rsi["close"].iloc[-1])

    lot_low_pnl = Lot(
        "l_rsi_low", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=9, avg_price=curr_rsi_price / 1.01, algo_state={"entry_stage": 2, "exit_stage": 0},
    )
    assert algo.evaluate_exit(lot_low_pnl, df_rsi) is None

    lot_ok_pnl = Lot(
        "l_rsi_ok", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=9, avg_price=curr_rsi_price / 1.04, algo_state={"entry_stage": 2, "exit_stage": 0},
    )
    sig_rsi = algo.evaluate_exit(lot_ok_pnl, df_rsi)
    assert sig_rsi is not None and sig_rsi.metadata["next_exit_stage"] == 1
    assert sig_rsi.qty == 3  # Stage 2 (3 units) -> Exit 1 peels 1/3

    # Stage 1 (1 unit) -> Exit 1 clears 100% of held shares
    lot_s1_ok = Lot(
        "l_rsi_s1", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=9, avg_price=curr_rsi_price / 1.04, algo_state={"entry_stage": 1, "exit_stage": 0},
    )
    sig_rsi_s1 = algo.evaluate_exit(lot_s1_ok, df_rsi)
    assert sig_rsi_s1 is not None
    assert sig_rsi_s1.qty == 9
    assert sig_rsi_s1.qty_ratio == 1.0
    assert sig_rsi_s1.metadata["next_exit_stage"] == 3

    # 3) macd_stayed_negative does not fire on shallow pullback above tenkan_sen with small pnl
    df_rebound = _fujimoto_df(
        [20000 - i * 100 for i in range(80)]
        + [12100, 12300, 12500, 12700, 12600, 12400, 12200, 12250, 12350]
    )
    ind_r = calculate_technical_indicators(df_rebound, min_bars=5)
    assert ind_r is not None
    if float(ind_r["macd_hist"].iloc[-1]) < 0.0 and float(ind_r["close"].iloc[-1]) >= float(ind_r["tenkan_sen"].iloc[-1]):
        lot_shallow = Lot(
            "l_m_sh", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
            qty=9, avg_price=float(ind_r["close"].iloc[-1]), algo_state={"entry_stage": 2, "exit_stage": 0},
        )
        assert algo.evaluate_exit(lot_shallow, df_rebound) is None


def test_kr_fujimoto_126_cloud_bar_guard_and_stage2_kijun_loss_exit() -> None:
    algo = default_registry.require("kr_fujimoto_126")

    # 1) Cloud-bottom exit is skipped when < 78 bars (Senkou Span B 52+26 not ready)
    short_df = _fujimoto_df([20000 - i * 100 for i in range(50)] + [15100, 15150])
    assert len(short_df) < 78
    s3_lot = Lot(
        "l_sh_s3", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=9, avg_price=15100.0, algo_state={"entry_stage": 3, "exit_stage": 0},
    )
    assert algo.evaluate_exit(s3_lot, short_df) is None

    # Stage 3 entry is also blocked when < 78 bars
    s2_lot_for_entry = Lot(
        "l_sh_s2e", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=3, avg_price=10000.0, algo_state={"entry_stage": 2, "exit_stage": 0},
    )
    up_short_df = _fujimoto_df([10000 + i * 100 for i in range(40)])
    assert algo.evaluate_entry("005930", up_short_df, extra={"existing_lot": s2_lot_for_entry, "fundamentals": THREE_UP_OK}) is None

    # 2) Stage 2 position below kijun_sen with pnl <= -2.0% exits in full (before -3.5% emergency stop)
    kijun_df = _fujimoto_df([10000] * 40 + [9900, 9850, 9800, 9780])  # -2.2% vs 10000, below kijun_sen
    s2_kijun_lot = Lot(
        "l_s2_kj", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=3, avg_price=10000.0, algo_state={"entry_stage": 2, "exit_stage": 0},
    )
    sig_kj = algo.evaluate_exit(s2_kijun_lot, kijun_df)
    assert sig_kj is not None
    assert sig_kj.qty == 3
    assert sig_kj.metadata["next_exit_stage"] == 3
    assert "기준선" in sig_kj.reason_text


def test_kr_fujimoto_126_exit_26bar_guard_keeps_stop_loss() -> None:
    algo = default_registry.require("kr_fujimoto_126")

    # Fewer than 26 bars: kijun-sen breakdown & MACD dead-cross exits are suppressed
    short_kijun_df = _fujimoto_df([10000] * 15 + [9900, 9850, 9800, 9780])  # 19 bars, -2.2% vs 10000
    assert len(short_kijun_df) < 26
    s2_lot = Lot(
        "l_s2_short", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=3, avg_price=10000.0, algo_state={"entry_stage": 2, "exit_stage": 0},
    )
    assert algo.evaluate_exit(s2_lot, short_kijun_df) is None

    s3_after_exit2 = Lot(
        "l_s3_short", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=6, avg_price=10000.0, algo_state={"entry_stage": 3, "exit_stage": 2},
    )
    assert algo.evaluate_exit(s3_after_exit2, short_kijun_df) is None

    # MACD dead cross with < 26 bars is also suppressed
    short_macd_df = _fujimoto_df([10000 + i * 50 for i in range(12)] + [10500, 10350, 10200, 10050])  # 16 bars
    assert len(short_macd_df) < 26
    s3_lot = Lot(
        "l_s3_macd_short", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20",
        qty=9, avg_price=9500.0, algo_state={"entry_stage": 3, "exit_stage": 0},
    )
    assert algo.evaluate_exit(s3_lot, short_macd_df) is None

    # Emergency stop loss STILL triggers even when < 26 bars
    short_stop_df = _fujimoto_df([10000] * 10 + [9400])  # 11 bars, -6.0% vs 10000
    assert len(short_stop_df) < 26
    sig_stop = algo.evaluate_exit(s2_lot, short_stop_df)
    assert sig_stop is not None
    assert sig_stop.qty == 3
    assert sig_stop.metadata["next_exit_stage"] == 3
    assert "비상 손절" in sig_stop.reason_text


def test_us_monthly_trend_and_fujimoto_use_usd_pricing() -> None:
    # US Monthly Trend: 12 monthly bars in USD with decimal prices
    closes = [100.0] * 10 + [98.5, 106.25]
    dates = [f"2025-{m:02d}-28" for m in range(1, 13)]
    monthly_df = pd.DataFrame(
        {"date": dates, "open": closes, "high": closes, "low": closes, "close": closes, "volume": [1000] * 11 + [1500]}
    )

    us_trend = default_registry.require("us_monthly_trend")
    buy_sig = us_trend.evaluate_entry("AAPL", monthly_df, extra={"monthly_df": monthly_df})
    assert buy_sig is not None
    assert buy_sig.market == Market.US
    assert buy_sig.algo_id == "us_monthly_trend"
    assert buy_sig.price == 106.25
    assert buy_sig.qty == 9  # $1,000 default budget // $106.25

    us_lot = Lot("l_us_tr", "AAPL", "US", "us_monthly_trend", "1.0.0", "2025-12-28", qty=5, avg_price=106.25)
    drop_df = pd.DataFrame(
        [{"date": "2026-01-10", "open": 98.0, "high": 98.0, "low": 97.25, "close": 97.25, "volume": 1000}]
    )
    sell_sig = us_trend.evaluate_exit(us_lot, drop_df)
    assert sell_sig is not None
    assert sell_sig.market == Market.US
    assert sell_sig.price == 97.25

    # US Fujimoto 1:2:6: RSI oversold rebound in USD
    us_fuj = default_registry.require("us_fujimoto_126")
    base = date(2026, 9, 1)
    prices = [100.0 - i * 2.5 for i in range(28)] + [30.0, 34.5]
    rows = [
        {"date": (base + timedelta(days=i)).strftime("%Y-%m-%d"), "open": p, "high": p + 0.5, "low": p - 0.5, "close": p, "volume": 1000}
        for i, p in enumerate(prices)
    ]
    df = pd.DataFrame(rows)
    fuj_buy = us_fuj.evaluate_entry("NVDA", df)
    assert fuj_buy is not None
    assert fuj_buy.market == Market.US
    assert fuj_buy.algo_id == "us_fujimoto_126"
    assert fuj_buy.price == 34.5
    assert fuj_buy.metadata["next_entry_stage"] == 1


def test_run_us_screening_generates_buy_and_sell_excluding_infinite_buying(tmp_path) -> None:
    from core.context import UserContext, UserCredentials
    from core.data.cache_store import SharedMarketCache
    from core.data.market_data_provider import HybridMarketDataProvider
    from core.execution.runner import run_us_screening
    from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager

    ctx = UserContext(
        user_id="tester_us",
        sheet_id="sheet_us",
        credentials=UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01"),
    )
    sheet = UserSheetManager(ctx, InMemorySheetBackend("sheet_us"))
    sheet.ensure_schema()

    # Open US lot on us_fujimoto_126 (should trigger stop-loss sell) and one on us_infinite_buying (should be excluded)
    sheet.upsert_lots([
        Lot("l_fuj_us", "NVDA", "US", "us_fujimoto_126", "1.0.0", "2026-09-01", qty=9, avg_price=50.0, algo_state={"entry_stage": 1, "exit_stage": 0}),
        Lot("l_inf_us", "TQQQ", "US", "us_infinite_buying", "1.0.0", "2026-09-01", qty=10, avg_price=100.0, algo_state={"current_round": 2.0}),
    ])

    base = date(2026, 9, 1)
    prices = [100.0 - i * 2.5 for i in range(28)] + [30.0, 34.5]
    df_nvda = pd.DataFrame([
        {"date": (base + timedelta(days=i)).strftime("%Y-%m-%d"), "open": p, "high": p + 0.5, "low": p - 0.5, "close": p, "volume": 1000}
        for i, p in enumerate(prices)
    ])
    df_tqqq = pd.DataFrame([
        {"date": (base + timedelta(days=i)).strftime("%Y-%m-%d"), "open": 50.0, "high": 51.0, "low": 49.0, "close": 50.0, "volume": 1000}
        for i in range(30)
    ])

    def fake_fdr(symbol: str, start: str, end: str) -> pd.DataFrame:
        return df_nvda if symbol == "NVDA" else df_tqqq

    provider = HybridMarketDataProvider(
        cache=SharedMarketCache(shared_dir=tmp_path),
        kis_client=None,
        fdr_reader=fake_fdr,
    )

    result = run_us_screening(
        ctx=ctx,
        sheet_manager=sheet,
        data_provider=provider,
        universe_symbols=["nvda", "aapl"],
        include_live_quotes_for_candidates=False,
    )

    # NVDA has an existing open us_fujimoto_126 lot at avg 50.0 vs curr 34.5 -> sell signal
    assert any(s.symbol == "NVDA" and s.market == Market.US for s in result["sell"])
    # TQQQ lot belongs to us_infinite_buying -> excluded from screening sells
    assert all(s.algo_id != "us_infinite_buying" for s in result["buy"] + result["sell"])

    result2 = run_us_screening(
        ctx=ctx,
        sheet_manager=sheet,
        data_provider=HybridMarketDataProvider(
            cache=SharedMarketCache(shared_dir=tmp_path / "c2"),
            kis_client=None,
            fdr_reader=lambda sym, s, e: df_nvda,
        ),
        universe_symbols=["msft"],
        include_live_quotes_for_candidates=False,
    )
    assert any(s.symbol == "MSFT" and s.algo_id == "us_fujimoto_126" and s.market == Market.US for s in result2["buy"])


def test_kr_fujimoto_126_no_addon_buy_after_exit_started() -> None:
    algo = default_registry.require("kr_fujimoto_126")
    # Bar 80 is a MACD golden cross (hist -1.34 -> +158) that also reclaims the 20-day SMA -> Stage 2 add-on
    df = _fujimoto_df([20000 - i * 100 for i in range(80)] + [14500])

    fresh = Lot("l_g1", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20", qty=4, avg_price=12000.0, algo_state={"entry_stage": 1, "exit_stage": 0})
    sig = algo.evaluate_entry("005930", df, extra={"existing_lot": fresh, "fundamentals": THREE_UP_OK})
    assert sig is not None
    assert sig.metadata["next_entry_stage"] == 2

    # Exits already started on the lot -> no more split-buys (option A)
    exiting = Lot("l_g2", "005930", "KR", "kr_fujimoto_126", "1.0.0", "2026-08-20", qty=3, avg_price=12000.0, algo_state={"entry_stage": 1, "exit_stage": 1})
    assert algo.evaluate_entry("005930", df, extra={"existing_lot": exiting, "fundamentals": THREE_UP_OK}) is None


def test_screening_skips_fujimoto_signal_with_pending_order(tmp_path) -> None:
    from core.context import UserContext, UserCredentials
    from core.data.cache_store import SharedMarketCache
    from core.data.market_data_provider import HybridMarketDataProvider
    from core.execution.runner import run_us_screening
    from core.ledger.models import PendingOrder, PendingOrderStatus
    from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager

    ctx = UserContext(
        user_id="tester_po",
        sheet_id="sheet_po",
        credentials=UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01"),
    )
    sheet = UserSheetManager(ctx, InMemorySheetBackend("sheet_po"))
    sheet.ensure_schema()

    base = date(2026, 9, 1)
    prices = [100.0 - i * 2.5 for i in range(28)] + [30.0, 34.5]
    df = pd.DataFrame([
        {"date": (base + timedelta(days=i)).strftime("%Y-%m-%d"), "open": p, "high": p + 0.5, "low": p - 0.5, "close": p, "volume": 1000}
        for i, p in enumerate(prices)
    ])

    def _screen(cache_dir):
        return run_us_screening(
            ctx=ctx,
            sheet_manager=sheet,
            data_provider=HybridMarketDataProvider(
                cache=SharedMarketCache(shared_dir=cache_dir), kis_client=None, fdr_reader=lambda sym, s, e: df
            ),
            universe_symbols=["msft"],
            include_live_quotes_for_candidates=False,
        )

    assert any(s.symbol == "MSFT" and s.algo_id == "us_fujimoto_126" for s in _screen(tmp_path / "a")["buy"])

    sheet.upsert_pending_orders([
        PendingOrder("0001", "MSFT", "US", "us_fujimoto_126", "1.0.0", "BUY", req_qty=1, limit_price=34.5,
                     status=PendingOrderStatus.SUBMITTED, order_date="2026-10-01", metadata={"next_entry_stage": 1})
    ])
    result = _screen(tmp_path / "b")
    assert not any(s.symbol == "MSFT" and s.algo_id == "us_fujimoto_126" for s in result["buy"])


def test_monthly_trend_and_cup_and_handle_skip_when_lot_held(monkeypatch) -> None:
    # 1. Monthly Trend (KR & US)
    monthly_df = pd.DataFrame(
        [
            {"date": f"2025-{m:02d}-28", "open": 90.0, "high": 95.0, "low": 88.0, "close": 90.0, "volume": 10000}
            for m in range(1, 12)
        ]
        + [
            {"date": "2025-12-28", "open": 90.0, "high": 102.0, "low": 89.0, "close": 101.0, "volume": 12000},
        ]
    )
    for algo_id, sym, mkt in [("kr_monthly_trend", "005930", "KR"), ("us_monthly_trend", "AAPL", "US")]:
        algo = default_registry.require(algo_id)
        assert algo.evaluate_entry(sym, monthly_df) is not None
        held = Lot("l_mt", sym, mkt, algo_id, "1.0.0", "2025-12-28", qty=5, avg_price=101.0)
        sink = {"conditions": [], "notes": []}
        assert algo.evaluate_entry(sym, monthly_df, extra={"existing_lot": held, "diagnostics": sink}) is None
        assert any("이미 보유 중" in n for n in sink["notes"])

    # 2. Cup & Handle (KR & US)
    base = date(2026, 1, 2)
    cup_df = pd.DataFrame(
        [
            {
                "date": (base + timedelta(days=i)).strftime("%Y-%m-%d"),
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0 if i < 39 else 102.5,
                "volume": 10000 if i < 39 else 30000,
            }
            for i in range(40)
        ]
    )
    fake_pattern = {
        "is_pattern": True,
        "is_breakout": True,
        "status": "breakout",
        "vol_ratio": 2.5,
        "pivot_price": 100.0,
        "target_price": 115.0,
        "stop_loss_price": 95.0,
        "p1_date": "2026-01-05",
        "p1_price": 100.0,
        "cup_low_date": "2026-01-20",
        "cup_low_price": 85.0,
        "p2_date": "2026-02-02",
        "p2_price": 100.0,
        "handle_low_date": "2026-02-07",
        "handle_low_price": 96.0,
        "breakout_date": "2026-02-10",
        "cup_depth_pct": 15.0,
        "handle_depth_pct": 4.0,
        "score": 85.0,
    }
    monkeypatch.setattr("core.algorithms.kr_cup_and_handle.detect_cup_and_handle", lambda **_kw: fake_pattern)
    for algo_id, sym, mkt in [("kr_cup_and_handle", "005930", "KR"), ("us_cup_and_handle", "NVDA", "US")]:
        algo = default_registry.require(algo_id)
        assert algo.evaluate_entry(sym, cup_df) is not None
        held = Lot("l_ch", sym, mkt, algo_id, "1.0.0", "2026-03-01", qty=3, avg_price=102.5)
        sink = {"conditions": [], "notes": []}
        assert algo.evaluate_entry(sym, cup_df, extra={"existing_lot": held, "diagnostics": sink}) is None
        assert any("이미 보유 중" in n for n in sink["notes"])


def test_monthly_trend_quality_filters() -> None:
    """Verify built-in box/volume, SMA slope, and candle-shape filters on monthly_trend without adding params."""
    dates = [f"2025-{m:02d}-28" for m in range(1, 13)]

    def _make_df(closes, opens=None, highs=None, lows=None, vols=None):
        opens = opens if opens is not None else closes
        highs = highs if highs is not None else [max(o, c) for o, c in zip(opens, closes)]
        lows = lows if lows is not None else [min(o, c) for o, c in zip(opens, closes)]
        vols = vols if vols is not None else ([1000] * 11 + [1500])
        return pd.DataFrame({"date": dates, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})

    for algo_id, sym in [("kr_monthly_trend", "005930"), ("us_monthly_trend", "AAPL")]:
        algo = default_registry.require(algo_id)

        # 0. Clean breakout passes
        clean_closes = [100.0] * 10 + [98.0, 106.0]
        clean_opens = [100.0] * 10 + [99.0, 99.0]
        clean_highs = [100.0] * 10 + [100.0, 108.0]  # upper wick 2 <= body 7
        clean_df = _make_df(clean_closes, opens=clean_opens, highs=clean_highs)
        sig = algo.evaluate_entry(sym, clean_df, extra={"monthly_df": clean_df})
        assert sig is not None

        # 1a. Sideways box breakout without clearing 6M box high (105) -> rejected
        box_closes = [100.0, 100.0, 100.0, 100.0, 100.0, 105.0, 97.0, 104.0, 98.0, 103.0, 98.0, 103.0]
        box_opens = [100.0] * 11 + [99.0]
        box_df = _make_df(box_closes, opens=box_opens)
        sink = {"conditions": [], "notes": []}
        assert algo.evaluate_entry(sym, box_df, extra={"monthly_df": box_df, "diagnostics": sink}) is None
        assert any(c.name == "박스권 상단 돌파" and not c.passed for c in sink["conditions"])

        # 1b. Breakout without volume confirmation (< 1.2x) -> rejected
        low_vol_df = _make_df(clean_closes, opens=clean_opens, highs=clean_highs, vols=[1000] * 11 + [1000])
        sink = {"conditions": [], "notes": []}
        assert algo.evaluate_entry(sym, low_vol_df, extra={"monthly_df": low_vol_df, "diagnostics": sink}) is None
        assert any(c.name == "돌파 거래량 배수" and not c.passed for c in sink["conditions"])

        # 3. Declining SMA10 (counter-trend rebound) -> rejected
        down_closes = [200.0, 190.0, 180.0, 170.0, 160.0, 150.0, 140.0, 130.0, 120.0, 110.0, 105.0, 145.0]
        down_opens = down_closes[:-1] + [110.0]
        down_df = _make_df(down_closes, opens=down_opens)
        sink = {"conditions": [], "notes": []}
        assert algo.evaluate_entry(sym, down_df, extra={"monthly_df": down_df, "diagnostics": sink}) is None
        assert any(c.name == "SMA(10) 기울기(%)" and not c.passed for c in sink["conditions"])

        # 4a. Bearish candle (close < open) -> rejected
        bear_opens = [100.0] * 10 + [99.0, 108.0]
        bear_df = _make_df(clean_closes, opens=bear_opens)
        sink = {"conditions": [], "notes": []}
        assert algo.evaluate_entry(sym, bear_df, extra={"monthly_df": bear_df, "diagnostics": sink}) is None
        assert any(c.name == "월봉 캔들 형태" and not c.passed for c in sink["conditions"])

        # 4b. Shooting-star / long upper wick (upper wick > body) -> rejected
        wick_opens = [100.0] * 10 + [99.0, 104.0]   # body = 2
        wick_highs = [100.0] * 10 + [100.0, 112.0]  # upper wick = 6 > body 2
        wick_df = _make_df(clean_closes, opens=wick_opens, highs=wick_highs)
        sink = {"conditions": [], "notes": []}
        assert algo.evaluate_entry(sym, wick_df, extra={"monthly_df": wick_df, "diagnostics": sink}) is None
        assert any(c.name == "월봉 캔들 형태" and not c.passed for c in sink["conditions"])


def test_detect_cup_and_handle_structural_guards() -> None:
    """Verify detect_cup_and_handle enforces true swing-high rims, overhead resistance, cup ceiling, and handle cap."""
    from core.indicators import calculate_technical_indicators, detect_cup_and_handle

    def _build_cup_df(
        *,
        pre_prices: list[float],
        cup_prices: list[float],
        handle_prices: list[float],
        breakout_close: float,
        breakout_vol: float = 2500.0,
    ) -> pd.DataFrame:
        closes = pre_prices + cup_prices + handle_prices + [breakout_close]
        base = date(2026, 1, 2)
        rows = []
        for i, c in enumerate(closes):
            rows.append(
                {
                    "date": (base + timedelta(days=i)).strftime("%Y-%m-%d"),
                    "open": c,
                    "high": c,
                    "low": c,
                    "close": c,
                    "volume": breakout_vol if i == len(closes) - 1 else 1000.0,
                }
            )
        return calculate_technical_indicators(pd.DataFrame(rows), min_bars=35)

    # Prior uptrend: 70 -> 100 over 20 bars (p1 at index 19 = 100.0)
    pre = [70.0 + 30.0 * (i / 19.0) for i in range(20)]
    # Smooth U-shaped cup over 28 bars: 100 -> 80 -> 100 (p2 at index 47 = 100.0)
    cup = [
        98.0, 95.0, 92.0, 89.0, 86.0, 84.0, 82.0, 81.0,
        80.0, 80.0, 80.5, 80.0, 81.0, 82.0, 83.0, 85.0,
        87.0, 89.0, 91.0, 93.0, 95.0, 96.5, 97.5, 98.5,
        99.0, 99.5, 99.8, 100.0,
    ]
    # Shallow handle over 6 bars: 98 -> 94 -> 99
    handle = [98.0, 96.0, 94.0, 95.0, 97.0, 99.0]

    # 1. Clean genuine Cup & Handle -> detected with exact p1 & p2 peaks
    clean_df = _build_cup_df(pre_prices=pre, cup_prices=cup, handle_prices=handle, breakout_close=102.0)
    pat = detect_cup_and_handle(clean_df)
    assert pat is not None and pat["is_pattern"] is True
    assert pat["is_breakout"] is True
    assert pat["p1_price"] == 100.0
    assert pat["p2_price"] == 100.0
    assert pat["cup_low_price"] == 80.0

    # 2. Mid-decline boundary cherry-picking (real peak 115 drops >40% to 65, so only falling slope ~98 fits rim_diff/depth)
    deep_pre = [70.0 + 45.0 * (i / 19.0) for i in range(20)]  # peak at 115.0
    deep_cup = [
        110.0, 104.0, 98.0, 90.0, 82.0, 75.0, 70.0, 67.0,
        65.0, 65.0, 66.0, 67.0, 70.0, 73.0, 76.0, 79.0,
        82.0, 85.0, 88.0, 90.0, 92.0, 94.0, 95.0, 96.0,
        97.0, 98.0, 99.0, 100.0,
    ]
    deep_df = _build_cup_df(pre_prices=deep_pre, cup_prices=deep_cup, handle_prices=handle, breakout_close=102.0)
    assert detect_cup_and_handle(deep_df, max_cup_depth=0.38) is None

    # 3. Overhead resistance before p1 (higher peak 115 ten bars before a lower local peak 100)
    overhead_pre = [
        70.0, 80.0, 90.0, 100.0, 110.0, 115.0, 108.0, 100.0, 92.0, 88.0,
        85.0, 86.0, 88.0, 90.0, 92.0, 94.0, 96.0, 98.0, 99.0, 100.0,
    ]
    overhead_df = _build_cup_df(pre_prices=overhead_pre, cup_prices=cup, handle_prices=handle, breakout_close=102.0)
    assert detect_cup_and_handle(overhead_df) is None

    # 4. Runaway handle surging >3% above p2 (handle_high=112 vs p2=100) -> rejected
    runaway_handle = [98.0, 95.0, 96.0, 104.0, 112.0, 108.0]
    runaway_df = _build_cup_df(pre_prices=pre, cup_prices=cup, handle_prices=runaway_handle, breakout_close=114.0)
    assert detect_cup_and_handle(runaway_df) is None

    # 5. Cup interior spike exceeding rims (108 inside cup vs p1=p2=100) -> rejected
    spiky_cup = list(cup)
    spiky_cup[18] = 108.0
    spiky_df = _build_cup_df(pre_prices=pre, cup_prices=spiky_cup, handle_prices=handle, breakout_close=102.0)
    assert detect_cup_and_handle(spiky_df) is None




# ---------------------------------------------------------------------------
# Cup & Handle entry guards (chase cap, trend filters, U-bottom, handle rules, score, intraday volume)
# ---------------------------------------------------------------------------
_CUP_PRE = [70.0 + 30.0 * (i / 19.0) for i in range(20)]  # 70 -> 100 prior advance (+43%)
_CUP_BODY = [
    98.0, 95.0, 92.0, 89.0, 86.0, 84.0, 82.0, 81.0,
    80.0, 80.0, 80.5, 80.0, 81.0, 82.0, 83.0, 85.0,
    87.0, 89.0, 91.0, 93.0, 95.0, 96.5, 97.5, 98.5,
    99.0, 99.5, 99.8, 100.0,
]
_CUP_HANDLE = [98.0, 96.0, 94.0, 95.0, 97.0, 99.0]


def _cup_raw_df(closes: list, *, last_vol: float = 2500.0, end_date: date = date(2026, 3, 31)) -> pd.DataFrame:
    start = end_date - timedelta(days=len(closes) - 1)
    return pd.DataFrame(
        [
            {
                "date": (start + timedelta(days=i)).strftime("%Y-%m-%d"),
                "open": c, "high": c, "low": c, "close": c,
                "volume": last_vol if i == len(closes) - 1 else 1000.0,
            }
            for i, c in enumerate(closes)
        ]
    )


def _cup_detect(closes: list, **kw):
    from core.indicators import calculate_technical_indicators, detect_cup_and_handle

    return detect_cup_and_handle(calculate_technical_indicators(_cup_raw_df(closes), min_bars=35), **kw)


def test_cup_and_handle_detector_rejects_v_bottom_flat_handle_and_follow_through() -> None:
    clean = _cup_detect(_CUP_PRE + _CUP_BODY + _CUP_HANDLE + [102.0])
    assert clean is not None and clean["status"] == "breakout"

    # Straight-line V bottom (only ~35% of bars in the lower third) -> rejected
    v_cup = [98, 96, 94, 92, 90, 88, 86, 84, 82, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 99, 99.5, 100]
    assert _cup_detect(_CUP_PRE + [float(x) for x in v_cup] + _CUP_HANDLE + [102.0]) is None

    # Flat "handle" with no pullback (0.1%) -> rejected
    assert _cup_detect(_CUP_PRE + _CUP_BODY + [99.9] * 4 + [102.0]) is None

    # Day after a breakout (or exact p2_price close in handle): must not be absorbed into the handle
    assert _cup_detect(_CUP_PRE + _CUP_BODY + _CUP_HANDLE + [102.0, 103.0]) is None
    assert _cup_detect(_CUP_PRE + _CUP_BODY + [98.0, 96.0, 94.0, 96.0, 100.0, 99.0] + [102.0]) is None

    # Prior advance below min_prior_gain -> rejected
    weak_pre = [88.0 + 12.0 * (i / 19.0) for i in range(20)]  # +13.6%
    assert _cup_detect(weak_pre + _CUP_BODY + _CUP_HANDLE + [102.0]) is None
    assert _cup_detect(weak_pre + _CUP_BODY + _CUP_HANDLE + [102.0], min_prior_gain=0.12) is not None

    # Steady large-cap 60-bar advance (+17.6% over 60 bars, only ~7.5% in last 25 bars) -> passes
    steady_pre = [85.0 + 15.0 * (i / 59.0) for i in range(60)]
    assert _cup_detect(steady_pre + _CUP_BODY + _CUP_HANDLE + [102.0]) is not None

    # Dead-cat bounce inside 60-bar window (130 -> 85 -> 100): blocked by 60-bar overhead resistance with detail note
    dead_cat_pre = (
        [130.0 - 45.0 * (i / 19.0) for i in range(20)]
        + [85.0 + 15.0 * (i / 39.0) for i in range(40)]
    )
    diag: dict = {}
    assert _cup_detect(dead_cat_pre + _CUP_BODY + _CUP_HANDLE + [102.0], diag=diag) is None
    assert "상위 저항" in diag.get("reason", "")

    # Detailed non-recommendation reason surfaced via algorithm diagnostics (V-bottom)
    sink = {"conditions": [], "notes": []}
    assert default_registry.require("kr_cup_and_handle").evaluate_entry(
        "005930",
        _cup_raw_df(_CUP_PRE + [float(x) for x in v_cup] + _CUP_HANDLE + [102.0]),
        extra={"diagnostics": sink},
    ) is None
    assert any("V자 바닥 탈락" in n for n in sink["notes"])


def test_cup_and_handle_bare_breakout_score_stays_below_threshold() -> None:
    pat = _cup_detect(_CUP_PRE + _CUP_BODY + _CUP_HANDLE + [102.0])
    assert pat is not None
    # 45 base + 10 tight rims + 15 vol-confirmed breakout = 70 (no dry-up, bottom ratio < 55%)
    assert pat["score"] == 70

    # Right rim 6% below the left rim, no handle volume dry-up: bare breakout only = 45 + 15 = 60 < 65
    wide_body = [
        98.0, 95.0, 92.0, 89.0, 86.0, 84.0, 82.0, 81.0,
        80.0, 80.0, 80.5, 80.0, 81.0, 82.0, 83.0, 84.0,
        85.0, 86.0, 87.0, 88.0, 89.0, 90.0, 91.0, 92.0,
        92.5, 93.0, 93.5, 94.0,
    ]
    wide_handle = [93.0, 92.0, 91.0, 91.5, 92.5, 93.5]
    wide = _cup_detect(_CUP_PRE + wide_body + wide_handle + [95.0])
    assert wide is not None and wide["status"] == "breakout"
    assert wide["score"] == 60
    # Algorithm layer: 1.4x volume (confirmed, but below the 1.5x bonus tier) keeps the total at 60 -> no BUY
    sink = {"conditions": [], "notes": []}
    assert default_registry.require("kr_cup_and_handle").evaluate_entry(
        "005930",
        _cup_raw_df(_CUP_PRE + wide_body + wide_handle + [95.0], last_vol=1400.0),
        params={"preset": "manual", "require_cup_volume_pattern": False},
        extra={"diagnostics": sink},
    ) is None
    score_cond = next(c for c in sink["conditions"] if c.name == "종합점수")
    assert score_cond.value == 60.0 and not score_cond.passed


def test_cup_and_handle_entry_blocks_chase_and_downtrend() -> None:
    algo = default_registry.require("kr_cup_and_handle")
    flat_vol_params = {"preset": "manual", "require_cup_volume_pattern": False}

    ok_sink = {"conditions": [], "notes": []}
    ok = algo.evaluate_entry(
        "005930",
        _cup_raw_df(_CUP_PRE + _CUP_BODY + _CUP_HANDLE + [102.0]),
        params=flat_vol_params,
        extra={"diagnostics": ok_sink},
    )
    assert ok is not None and ok.metadata["target_price"] > ok.price
    # Screening chart (diagnostics) and order-dialog overlay (signal metadata) share one payload
    assert ok.metadata["cup_pattern"] == ok_sink["cup_pattern"]
    assert ok.metadata["cup_pattern"]["breakout_date"] == ok.metadata["cup_pattern"]["handle_end_date"]

    # +25% gap above the pivot: chase cap and target-below-price guards fail
    sink = {"conditions": [], "notes": []}
    gap_df = _cup_raw_df(_CUP_PRE + _CUP_BODY + _CUP_HANDLE + [125.0])
    assert algo.evaluate_entry("005930", gap_df, params=flat_vol_params, extra={"diagnostics": sink}) is None
    failed = {c.name for c in sink["conditions"] if not c.passed}
    assert {"돌파 추격 상한(%)", "목표가 여유"} <= failed

    # Cup formed after a -65% crash >60 bars ago and a long flat base -> passes 60-bar resistance, fails 52-week-high filter
    down = [200.0 - 130.0 * (i / 39.0) for i in range(40)] + [70.0] * 50
    sink = {"conditions": [], "notes": []}
    down_df = _cup_raw_df(down + _CUP_PRE + _CUP_BODY + _CUP_HANDLE + [102.0])
    assert algo.evaluate_entry("005930", down_df, params=flat_vol_params, extra={"diagnostics": sink}) is None
    assert any(c.name == "52주 고점 대비 하락률(%)" and not c.passed for c in sink["conditions"])


def test_cup_and_handle_intraday_volume_projection() -> None:
    from datetime import datetime

    from core.indicators import expected_intraday_volume_fraction
    from core.market_calendar import KST, US_EASTERN, regular_session_elapsed_minutes

    # Session clock helpers
    assert regular_session_elapsed_minutes("KR", dt=datetime(2026, 12, 15, 10, 0, tzinfo=KST)) == (60.0, 390.0)
    assert regular_session_elapsed_minutes("US", dt=datetime(2026, 12, 15, 10, 0, tzinfo=US_EASTERN)) == (30.0, 390.0)
    assert regular_session_elapsed_minutes("KR", dt=datetime(2026, 12, 15, 16, 0, tzinfo=KST)) is None
    assert regular_session_elapsed_minutes("KR", dt=datetime(2026, 12, 19, 10, 0, tzinfo=KST)) is None  # Saturday
    # U-shaped profile: front-loaded (more than the linear share early on), monotonic, full at close
    assert expected_intraday_volume_fraction(0.10) > 0.10
    assert expected_intraday_volume_fraction(0.5) < expected_intraday_volume_fraction(0.75)
    assert expected_intraday_volume_fraction(1.0) == 1.0

    algo = default_registry.require("kr_cup_and_handle")
    today = date(2026, 12, 15)
    closes = _CUP_PRE + _CUP_BODY + _CUP_HANDLE + [102.0]
    # 500 shares traded by 10:00 KST (half of the 20-day average full-day volume)
    live_df = _cup_raw_df(closes, last_vol=500.0, end_date=today)

    # 10:00 KST: 500 / ~26.5% expected share ≈ 1.9x projected -> breakout volume confirmed
    flat_vol_params = {"preset": "manual", "require_cup_volume_pattern": False}
    sink = {"conditions": [], "notes": []}
    sig = algo.evaluate_entry(
        "005930",
        live_df,
        params=flat_vol_params,
        extra={"diagnostics": sink, "now": datetime(2026, 12, 15, 10, 0, tzinfo=KST)},
    )
    assert sig is not None
    assert any("장중 거래량 보정" in n for n in sink["notes"])
    vol_cond = next(c for c in sink["conditions"] if c.name == "거래량 배수")
    assert vol_cond.passed and 1.8 <= vol_cond.value <= 2.0

    # Same 500 shares as a completed daily candle (after close) -> 0.5x, not confirmed
    sink = {"conditions": [], "notes": []}
    assert algo.evaluate_entry(
        "005930",
        live_df,
        params=flat_vol_params,
        extra={"diagnostics": sink, "now": datetime(2026, 12, 15, 17, 0, tzinfo=KST)},
    ) is None
    assert not any("장중 거래량 보정" in n for n in sink["notes"])

    # 09:00 / 09:10 KST: inside the opening grace window -> volume verdict withheld without projecting an inflated ratio
    for minute in (0, 10):
        sink = {"conditions": [], "notes": []}
        assert algo.evaluate_entry(
            "005930",
            live_df,
            params=flat_vol_params,
            extra={"diagnostics": sink, "now": datetime(2026, 12, 15, 9, minute, tzinfo=KST)},
        ) is None
        assert any("장 초반 유예" in n for n in sink["notes"])
        vol_cond = next(c for c in sink["conditions"] if c.name == "거래량 배수")
        assert not vol_cond.passed and "판정 보류" in vol_cond.desc and vol_cond.value == 0.5

    # Last bar is yesterday's completed candle during today's session -> no projection applied
    sink = {"conditions": [], "notes": []}
    algo.evaluate_entry(
        "005930",
        _cup_raw_df(closes, last_vol=500.0, end_date=date(2026, 12, 14)),
        params=flat_vol_params,
        extra={"diagnostics": sink, "now": datetime(2026, 12, 15, 10, 0, tzinfo=KST)},
    )
    assert not any("장중 거래량 보정" in n for n in sink["notes"])


def test_cup_and_handle_stage1_pre_candidate_promotes_to_stage2_intraday(monkeypatch) -> None:
    """Yesterday's forming-handle stock is promoted to Stage 2 live quote during regular hours and triggers BUY on breakout."""
    from datetime import datetime

    from core.context import UserContext, UserCredentials
    from core.data.market_data_provider import HybridMarketDataProvider
    from core.execution.runner import run_kr_screening
    from core.market_calendar import KST
    from core.sheets.user_sheet_manager import InMemorySheetBackend, UserSheetManager

    algo = default_registry.require("kr_cup_and_handle")
    yesterday_closes = _CUP_PRE + _CUP_BODY + _CUP_HANDLE  # ends at 99.0 (< pivot 100.0), near_pivot
    yesterday_df = _cup_raw_df(yesterday_closes, last_vol=1000.0, end_date=date(2026, 12, 14))
    flat_df = _cup_raw_df([100.0] * len(yesterday_closes), last_vol=1000.0, end_date=date(2026, 12, 14))

    # Direct unit check: promoted at 10:00 KST, NOT promoted during 09:10 grace or 17:00 after-hours
    flat_vol_params = {"preset": "manual", "require_cup_volume_pattern": False}
    for hour, minute, expect_promote in [(10, 0, True), (9, 10, False), (17, 0, False)]:
        extra = {"allow_stage2_candidate": True, "now": datetime(2026, 12, 15, hour, minute, tzinfo=KST), "diagnostics": {"conditions": [], "notes": []}}
        assert algo.evaluate_entry("005930", yesterday_df, params=flat_vol_params, extra=extra) is None
        assert bool(extra.get("stage2_candidate", False)) is expect_promote

    # Stale 2-day-old bar or far-below-pivot (-8%) handle -> NOT promoted
    stale_df = _cup_raw_df(yesterday_closes, last_vol=1000.0, end_date=date(2026, 12, 11))
    extra_stale = {"allow_stage2_candidate": True, "now": datetime(2026, 12, 15, 10, 0, tzinfo=KST), "diagnostics": {"conditions": [], "notes": []}}
    assert algo.evaluate_entry("005930", stale_df, params=flat_vol_params, extra=extra_stale) is None
    assert not extra_stale.get("stage2_candidate", False)

    deep_handle_df = _cup_raw_df(_CUP_PRE + _CUP_BODY + [98.0, 96.0, 94.0, 93.0, 92.5, 92.0], last_vol=1000.0, end_date=date(2026, 12, 14))
    extra_far = {"allow_stage2_candidate": True, "now": datetime(2026, 12, 15, 10, 0, tzinfo=KST), "diagnostics": {"conditions": [], "notes": []}}
    assert algo.evaluate_entry("005930", deep_handle_df, params=flat_vol_params, extra=extra_far) is None
    assert not extra_far.get("stage2_candidate", False)
    assert any("미추천 사유:" in n for n in extra_far["diagnostics"]["notes"])

    # End-to-end runner test: Stage 1 has yesterday's candle; Stage 2 stitches 10:00 KST breakout quote ONLY for the pattern stock
    session_dt = datetime(2026, 12, 15, 10, 0, tzinfo=KST)
    monkeypatch.setattr("core.execution.runner.is_market_regular_session_open", lambda mkt, **_kw: True)
    monkeypatch.setattr(
        "core.algorithms.kr_cup_and_handle.regular_session_elapsed_minutes",
        lambda mkt, dt=None, **_kw: (60.0, 390.0),
    )
    monkeypatch.setattr(
        "core.algorithms.kr_cup_and_handle.market_now",
        lambda mkt, dt=None: session_dt,
    )
    monkeypatch.setattr(
        "core.algorithms.kr_cup_and_handle.last_closed_session",
        lambda mkt, dt=None, **_kw: date(2026, 12, 14),
    )

    live_calls: list[str] = []

    class _StubProvider:
        kis_client = object()
        fundamental_provider = None
        fundamental_status = ""

        def get_batch_daily_ohlcv(self, symbols, market="KR", progress_callback=None):
            return {"005930": yesterday_df.copy(), "000660": flat_df.copy()}

        def get_live_quote(self, symbol, market="KR"):
            live_calls.append(symbol)
            return {"price": 102.0, "open": 99.5, "high": 102.5, "low": 99.0, "volume": 500.0}

        def stitch_live_quote_if_applicable(self, df, quote, market="KR"):
            return HybridMarketDataProvider.stitch_live_quote(df, quote, today_str="2026-12-15")

    ctx = UserContext(
        user_id="test_stage2",
        sheet_id="sheet_stage2",
        credentials=UserCredentials(kis_app_key="k", kis_app_secret="s", kis_account_no="12345678-01"),
    )
    sheet = UserSheetManager(ctx, InMemorySheetBackend("sheet_stage2"))
    sheet.ensure_schema()
    sheet.save_algorithm_config(
        "kr_cup_and_handle",
        True,
        {"preset": "manual", "require_cup_volume_pattern": False},
    )
    res = run_kr_screening(
        ctx=ctx,
        sheet_manager=sheet,
        data_provider=_StubProvider(),
        universe_symbols=["005930", "000660"],
        include_live_quotes_for_candidates=True,
        selected_algo_ids=["kr_cup_and_handle"],
    )
    assert live_calls == ["005930"]  # flat stock 000660 never wasted a KIS API call
    assert len(res["buy"]) == 1
    assert res["buy"][0].symbol == "005930"
    assert res["buy"][0].price == 102.0
    assert "장중 예상" in res["buy"][0].reason_text

    # Single-target Stage 2 live quote error must not crash screening; declined stitch keeps phase="daily"
    class _FailingQuoteProvider(_StubProvider):
        def get_live_quote(self, symbol, market="KR"):
            raise RuntimeError("KIS 429")

    res_err = run_kr_screening(
        ctx=ctx,
        sheet_manager=sheet,
        data_provider=_FailingQuoteProvider(),
        universe_symbols=["005930"],
        include_live_quotes_for_candidates=True,
        selected_algo_ids=["kr_cup_and_handle"],
    )
    assert res_err["buy"] == []
    assert res_err["diagnostics"][0]["live"] is False
    assert res_err["diagnostics"][0]["algos"][0]["phase"] == "daily"

    class _NoStitchProvider(_StubProvider):
        def stitch_live_quote_if_applicable(self, df, quote, market="KR"):
            return df  # declined to stitch (e.g. session closed between Stage 1 & Stage 2)

    res_nostitch = run_kr_screening(
        ctx=ctx,
        sheet_manager=sheet,
        data_provider=_NoStitchProvider(),
        universe_symbols=["005930"],
        include_live_quotes_for_candidates=True,
        selected_algo_ids=["kr_cup_and_handle"],
    )
    assert res_nostitch["diagnostics"][0]["live"] is False
    assert res_nostitch["diagnostics"][0]["algos"][0]["phase"] == "daily"

    # Stitch exception must not crash screening
    class _FailingStitchProvider(_StubProvider):
        def stitch_live_quote_if_applicable(self, df, quote, market="KR"):
            raise ValueError("malformed quote")

    res_stitch_err = run_kr_screening(
        ctx=ctx,
        sheet_manager=sheet,
        data_provider=_FailingStitchProvider(),
        universe_symbols=["005930"],
        include_live_quotes_for_candidates=True,
        selected_algo_ids=["kr_cup_and_handle"],
    )
    assert res_stitch_err["buy"] == []
    assert res_stitch_err["diagnostics"][0]["live"] is False

    # 52w drawdown failing at yesterday's close (26.8% > 25%) but passing at pivot (24.5% <= 25%) -> promoted!
    dd_pre = [132.5] + [70.0] * 55 + _CUP_PRE
    dd_handle = [98.0, 96.0, 94.0, 95.0, 96.0, 97.0]  # -3% below pivot 100
    dd_df = _cup_raw_df(dd_pre + _CUP_BODY + dd_handle, last_vol=1000.0, end_date=date(2026, 12, 14))
    extra_dd = {"allow_stage2_candidate": True, "now": session_dt, "diagnostics": {"conditions": [], "notes": []}}
    assert algo.evaluate_entry("005930", dd_df, params=flat_vol_params, extra=extra_dd) is None
    assert extra_dd.get("stage2_candidate") is True

    # High-only update on existing bar counts as live_stitched
    from core.execution.runner import _was_live_stitched

    hi_df = yesterday_df.copy()
    hi_df.loc[hi_df.index[-1], "high"] = float(hi_df["high"].iloc[-1]) + 3.0
    assert _was_live_stitched(yesterday_df, hi_df) is True

    # Cap overflow annotates dropped pre-candidate diagnostics
    monkeypatch.setattr("core.execution.runner._MAX_STAGE2_PRE_CANDIDATES", 1)
    farther_df = _cup_raw_df(_CUP_PRE + _CUP_BODY + [98.0, 96.0, 94.0, 95.0, 96.0, 96.5], last_vol=1000.0, end_date=date(2026, 12, 14))

    class _TwoPreProvider(_StubProvider):
        def get_batch_daily_ohlcv(self, symbols, market="KR", progress_callback=None):
            return {"005930": yesterday_df.copy(), "000660": farther_df.copy()}

    live_calls.clear()
    res_cap = run_kr_screening(
        ctx=ctx,
        sheet_manager=sheet,
        data_provider=_TwoPreProvider(),
        universe_symbols=["005930", "000660"],
        include_live_quotes_for_candidates=True,
        selected_algo_ids=["kr_cup_and_handle"],
    )
    assert live_calls == ["005930"]  # closer to pivot (-1%) beats farther (-3.5%)
    dropped_diag = next(d for d in res_cap["diagnostics"] if d["symbol"] == "000660")
    assert any("승격 상한(1종목) 초과" in n for n in dropped_diag["algos"][0]["notes"])


def test_fujimoto_held_lot_stages_promote_to_stage2_intraday() -> None:
    """Held Fujimoto lots at entry_stage 1 or 2 are promoted to Stage 2 live re-evaluation during regular hours."""
    from datetime import datetime

    from core.market_calendar import KST

    algo = default_registry.require("us_fujimoto_126")
    # Flat/downtrend series ending on previous closed session (2026-12-14 for Tuesday 2026-12-15 ET)
    closes = [100.0 - i * 0.2 for i in range(90)]
    yesterday_df = _cup_raw_df(closes, last_vol=1000.0, end_date=date(2026, 12, 14))
    stale_df = _cup_raw_df(closes, last_vol=1000.0, end_date=date(2026, 12, 11))

    # 2026-12-15 11:00 ET == 2026-12-16 01:00 KST (during US regular session, after grace)
    in_session_dt = datetime(2026, 12, 16, 1, 0, tzinfo=KST)
    off_session_dt = datetime(2026, 12, 15, 22, 0, tzinfo=KST)

    for stage in (1, 2):
        lot = Lot(
            lot_id=f"L-FUJI-S{stage}",
            symbol="MSFT",
            market="US",
            algo_id="us_fujimoto_126",
            algo_version="1.0.0",
            buy_date="2026-12-10",
            qty=1,
            avg_price=82.0,
            algo_state={"entry_stage": stage, "exit_stage": 0},
        )
        extra_ok = {
            "existing_lot": lot,
            "allow_stage2_candidate": True,
            "now": in_session_dt,
            "diagnostics": {"conditions": [], "notes": []},
        }
        assert algo.evaluate_entry("MSFT", yesterday_df, extra=extra_ok) is None
        assert extra_ok.get("stage2_candidate") is True
        assert extra_ok.get("stage2_pivot_gap") == 0.0
        assert any(f"{stage + 1}단계 추가매수 대기 후보" in n for n in extra_ok["diagnostics"]["notes"])

        # Off-hours -> NOT promoted
        extra_off = {
            "existing_lot": lot,
            "allow_stage2_candidate": True,
            "now": off_session_dt,
            "diagnostics": {"conditions": [], "notes": []},
        }
        assert algo.evaluate_entry("MSFT", yesterday_df, extra=extra_off) is None
        assert not extra_off.get("stage2_candidate", False)

        # Stale bar -> NOT promoted
        extra_stale = {
            "existing_lot": lot,
            "allow_stage2_candidate": True,
            "now": in_session_dt,
            "diagnostics": {"conditions": [], "notes": []},
        }
        assert algo.evaluate_entry("MSFT", stale_df, extra=extra_stale) is None
        assert not extra_stale.get("stage2_candidate", False)


def test_cup_and_handle_volume_bottom_bars_and_golden_cross() -> None:
    """Verify the 3 added Cup & Handle guards: internal volume pattern, min_bottom_bars, and MA50>MA200 filter."""
    from core.algorithms.kr_cup_and_handle import CUP_PRESETS
    from core.indicators import calculate_technical_indicators, detect_cup_and_handle

    # 1. Preset defaults match the 3 enhancements
    assert CUP_PRESETS["strict"]["require_cup_volume_pattern"] is True
    assert CUP_PRESETS["strict"]["min_bottom_bars"] == 8
    assert CUP_PRESETS["strict"]["require_golden_cross"] is True
    assert CUP_PRESETS["balanced"]["require_cup_volume_pattern"] is False
    assert CUP_PRESETS["balanced"]["min_bottom_bars"] == 6
    assert CUP_PRESETS["balanced"]["require_golden_cross"] is False
    assert CUP_PRESETS["aggressive"]["require_cup_volume_pattern"] is False
    assert CUP_PRESETS["aggressive"]["min_bottom_bars"] == 4
    assert CUP_PRESETS["aggressive"]["require_golden_cross"] is False

    # 2. Internal cup volume pattern: decline high -> bottom dry -> right recovery high
    closes = _CUP_PRE + _CUP_BODY + _CUP_HANDLE + [102.0]
    base_df = _cup_raw_df(closes, last_vol=2500.0)
    cup_start = len(_CUP_PRE)  # index 20
    cup_end = cup_start + len(_CUP_BODY) - 1  # p2 index 47
    vols = [1000.0] * len(closes)
    for idx in range(cup_start, cup_end):
        price = closes[idx]
        if price <= 86.67:
            vols[idx] = 500.0  # bottom dry-up (<= 0.90x decline)
        elif idx < cup_start + 10:
            vols[idx] = 1000.0  # left decline
        else:
            vols[idx] = 1200.0  # right recovery (>= 1.10x bottom)
    vols[-1] = 2500.0
    vol_df = base_df.copy()
    vol_df["volume"] = vols
    vol_ind = calculate_technical_indicators(vol_df, min_bars=35)
    pat_ok = detect_cup_and_handle(vol_ind, min_bottom_bars=8, require_cup_volume_pattern=True)
    assert pat_ok is not None
    assert pat_ok["cup_vol_dryup"] is True
    assert pat_ok["cup_vol_recovery"] is True
    assert pat_ok["bottom_bars"] >= 8
    # Base 45 + tight rims 10 + breakout vol 15 + dry-up 5 + recovery 5 = 80
    assert pat_ok["score"] == 80

    # Flat volume rejected when require_cup_volume_pattern=True
    flat_ind = calculate_technical_indicators(base_df, min_bars=35)
    diag: dict = {}
    assert detect_cup_and_handle(flat_ind, min_bottom_bars=8, require_cup_volume_pattern=True, diag=diag) is None
    assert "컵 내부 거래량 패턴 미충족" in diag.get("reason", "")

    # High-volume bottom (no dry-up) rejected when require_cup_volume_pattern=True
    wet_df = vol_df.copy()
    wet_vols = list(vols)
    for idx in range(cup_start, cup_end):
        if closes[idx] <= 86.67:
            wet_vols[idx] = 1500.0
    wet_df["volume"] = wet_vols
    wet_ind = calculate_technical_indicators(wet_df, min_bars=35)
    assert detect_cup_and_handle(wet_ind, min_bottom_bars=8, require_cup_volume_pattern=True) is None

    # 3. min_bottom_bars: shorter 20-bar cup with only 5-6 bars in the lower third fails at 8, passes at 4
    short_cup = [
        98.0, 95.0, 92.0, 89.0, 85.0, 82.0, 80.0, 80.0, 81.0, 84.0,
        88.0, 91.0, 94.0, 96.0, 97.5, 98.5, 99.0, 99.5, 99.8, 100.0,
    ]
    short_ind = calculate_technical_indicators(_cup_raw_df(_CUP_PRE + short_cup + _CUP_HANDLE + [102.0]), min_bars=35)
    assert detect_cup_and_handle(short_ind, min_bottom_ratio=0.25, min_bottom_bars=4) is not None
    diag_b: dict = {}
    assert detect_cup_and_handle(short_ind, min_bottom_ratio=0.25, min_bottom_bars=8, diag=diag_b) is None
    assert "V자 바닥 탈락" in diag_b.get("reason", "")

    # 4. MA50 > MA200 golden-cross & rising MA200 filter (200+ bars)
    algo = default_registry.require("kr_cup_and_handle")
    cup_part = _CUP_PRE + _CUP_BODY + _CUP_HANDLE + [102.0]
    cup_vols = vols

    # Rising long-term history -> MA50 > MA200 and MA200 rising -> passes
    bull_prefix = [50.0 + 20.0 * (i / 179.0) for i in range(180)]
    bull_df = _cup_raw_df(bull_prefix + cup_part)
    bull_df["volume"] = [1000.0] * len(bull_prefix) + cup_vols
    bull_sig = algo.evaluate_entry("005930", bull_df)
    assert bull_sig is not None
    assert any(c.name == "정배열 (MA50 > MA200)" and c.passed for c in bull_sig.conditions)

    # Bearish long-term history (highs long ago -> MA50 < MA200) -> blocked in strict, allowed when toggled off
    bear_prefix = [110.0 - 40.0 * (i / 179.0) for i in range(180)]
    bear_df = _cup_raw_df(bear_prefix + cup_part)
    bear_df["volume"] = [1000.0] * len(bear_prefix) + cup_vols
    sink = {"conditions": [], "notes": []}
    assert algo.evaluate_entry("005930", bear_df, extra={"diagnostics": sink}) is None
    assert any(c.name == "정배열 (MA50 > MA200)" and not c.passed for c in sink["conditions"])
    assert (
        algo.evaluate_entry(
            "005930",
            bear_df,
            params={"preset": "manual", "require_golden_cross": False, "max_drawdown_from_52w_high": 0.40},
        )
        is not None
    )


