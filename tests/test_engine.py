# -*- coding: utf-8 -*-
"""
Court Engine 的不变量测试 —— v2.0 §八 里「fail 即 build fail」的那几条。

共同特征：便宜、快、且一旦破掉就说明回测数字不可信。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tsq.core import Signal, canon_frame, is_cash_like, price_band  # noqa: E402
from tsq.engine import CostModel, CourtEngine, ExecModel, TruncatedFeed  # noqa: E402
from tsq.strategy import EqualWeight, MinVolRotation  # noqa: E402

SYMS = ["sh510300", "sh510500", "sz159915", "sh588000", "sh518880", "sh511990"]


def _synth(n: int = 300, seed: int = 7, start: str = "2025-01-02") -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    out = {}
    for k, s in enumerate(SYMS):
        base = 4.0 if s != "sh511990" else 100.0
        sigma = 0.0001 if s == "sh511990" else 0.012 + 0.002 * k
        close = base * np.exp(np.cumsum(rng.normal(0, sigma, n)))
        out[s] = canon_frame(pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "open": close * (1 + rng.normal(0, 0.001, n)),
            "high": close * 1.01, "low": close * 0.99, "close": close,
            "volume": np.full(n, 5_000_000.0), "amount": close * 5_000_000.0,
        }), s)
    return out


def _flat(n: int = 40) -> dict:
    """完全平坦的价格 —— 用于隔离测试约束本身。"""
    dates = pd.bdate_range("2025-01-02", periods=n)
    out = {}
    for s in SYMS:
        px = 4.0 if s != "sh511990" else 100.0
        out[s] = canon_frame(pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "open": px, "high": px * 1.001, "low": px * 0.999, "close": px,
            "volume": np.full(n, 5_000_000.0), "amount": px * 5_000_000.0,
        }), s)
    return out


def _cal(data) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(data["sh510300"].index.get_level_values("date").unique()))


class TestConservation:
    """守恒律 —— 一条断言抓住 80% 的撮合 bug。"""

    def test_no_violations(self):
        data = _synth()
        r = CourtEngine(data, _cal(data), initial_cash=100_000.0).run(
            EqualWeight(universe=SYMS, rebalance_every=10))
        assert r.fills, "应当有成交"
        assert not r.violations, f"守恒律违规: {r.violations[:3]}"

    def test_cash_never_negative(self):
        data = _synth()
        r = CourtEngine(data, _cal(data), initial_cash=100_000.0).run(
            MinVolRotation(lookback=30, topk=2, universe=SYMS, rebalance_every=10))
        assert float(r.cash.min()) >= -1e-6, f"现金穿负: {r.cash.min()}"


class TestNoLookahead:

    def test_truncated_feed_hides_future(self):
        df = _synth(n=100)["sh510300"]
        feed = TruncatedFeed(df, "sh510300", upto=50)
        assert len(feed) == 50
        with pytest.raises(IndexError):
            _ = feed.close.iloc[50]

    def test_exec_price_is_next_bar(self):
        """信号在 bar0 产生、bar1 成交；bar3 起价格翻倍，首笔必须仍是 4 元附近。"""
        dates = pd.bdate_range("2025-01-02", periods=6)
        rows = []
        for i, d in enumerate(dates):
            px = 4.0 if i < 3 else 8.0
            rows.append({"date": d.strftime("%Y-%m-%d"), "open": px, "high": px * 1.001,
                         "low": px * 0.999, "close": px, "volume": 5e6, "amount": px * 5e6})
        data = {"sh510300": canon_frame(pd.DataFrame(rows), "sh510300")}
        r = CourtEngine(data, pd.DatetimeIndex(dates), initial_cash=100_000.0).run(
            EqualWeight(universe=["sh510300"], rebalance_every=2))
        assert r.fills
        assert r.fills[0].price < 5.0, f"首笔 {r.fills[0].price} 表明在同根而非次根成交"

    def test_assumption_trace_present(self):
        data = _synth(n=200)
        r = CourtEngine(data, _cal(data), initial_cash=100_000.0).run(
            EqualWeight(universe=SYMS, rebalance_every=20))
        assert r.fills[0].assumption_trace.get("exec_model") == ExecModel.NAME


class TestETFConstraints:

    def test_price_band_by_class(self):
        assert price_band("sh511990") is None, "货币 ETF 不适用涨跌停"
        assert price_band("sh510300") == 0.10
        assert price_band("sh588000") == 0.20, "科创 ETF 应为 20%"

    def test_cash_like_detected(self):
        assert is_cash_like("sh511990") and not is_cash_like("sh510300")

    def test_cash_like_excluded_by_default(self):
        """否则 MinVol 会永远选中货币 ETF 并静默退化成"持有货币基金"。"""
        data = _synth(n=300)
        r = CourtEngine(data, _cal(data), initial_cash=100_000.0).run(
            MinVolRotation(lookback=30, topk=1, universe=SYMS, rebalance_every=20))
        bought = {f.symbol for f in r.fills if f.side == "BUY"}
        assert "sh511990" not in bought

    def test_no_same_day_round_trip(self):
        """
        T+1 的真实可验证形式：**任一标的不得在同一日既买又卖**。

        注意一个反直觉的事实：因为引擎的信号在**次一根 bar** 才成交，
        T+1 在这里是**结构性满足**的 —— 买入发生在 bar i+1，最早只能
        在 bar i+2 卖出。所以 engine 里那道 T+1 检查实际不可达，
        它是留作防御的（若将来改为同根执行，它会立刻生效）。

        因此这里测真正的不变量：不存在同日往返交易。
        """
        data = _flat(n=40)

        class FlipFlop:
            """每根 bar 在 A/B 间切换，制造最大换手压力。"""
            def on_bar(self, feeds, cash, pos):
                ts = list(feeds.values())[0].dates[-1]
                sym = "sh510300" if len(feeds["sh510300"]) % 2 == 0 else "sh510500"
                return [Signal(ts, sym, 1.0)]

        r = CourtEngine(data, _cal(data), initial_cash=100_000.0).run(FlipFlop())
        assert r.fills, "应当有成交"
        by_day: dict = {}
        for f in r.fills:
            by_day.setdefault(f.ts, {}).setdefault(f.symbol, set()).add(f.side)
        for d, syms in by_day.items():
            for sym, sides in syms.items():
                assert not ({"BUY", "SELL"} <= sides), \
                    f"{d.date()} {sym} 出现同日往返交易（违反 T+1）"

    def test_lot_size_multiple_of_100(self):
        data = _synth()
        r = CourtEngine(data, _cal(data), initial_cash=100_000.0).run(
            EqualWeight(universe=SYMS, rebalance_every=10))
        for f in r.fills:
            assert f.qty % 100 == 0, f"{f.symbol} 成交 {f.qty} 非整手"

    def test_min_commission_blocks_tiny_order(self):
        """1 万本金买不起 1 手货币 ETF（100 元 × 100 份 = 1 万）。"""
        data = _flat(n=40)
        cal = pd.DatetimeIndex(sorted(data["sh511990"].index.get_level_values("date").unique()))
        r = CourtEngine(data, cal, initial_cash=10_000.0, cost=CostModel()).run(
            EqualWeight(universe=["sh511990"], rebalance_every=5))
        assert not r.fills, "1 万本金不应买得起 1 手 100 元的货币 ETF"


class TestDeterminism:
    """同输入两次运行必须逐字段一致。"""

    def test_same_input_same_output(self):
        data = _synth(seed=42)
        a = CourtEngine(data, _cal(data), initial_cash=100_000.0).run(
            EqualWeight(universe=SYMS, rebalance_every=10))
        b = CourtEngine(data, _cal(data), initial_cash=100_000.0).run(
            EqualWeight(universe=SYMS, rebalance_every=10))
        pd.testing.assert_series_equal(a.nav, b.nav)
        assert [f.qty for f in a.fills] == [f.qty for f in b.fills]
