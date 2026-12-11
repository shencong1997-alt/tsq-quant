# -*- coding: utf-8 -*-
"""
致命缺陷回归测试 —— 每一个测试对应一个**实际发生过**的 bug。

这些不是"锦上添花"的测试：它们锁死的是会静默产生错误结论的行为。
测试名即缺陷名，便于日后回溯。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tsq.core import canon_frame  # noqa: E402
from tsq.engine import CourtEngine  # noqa: E402
from tsq.factor_qc import _rowwise_corr, symmetric_orthogonalize  # noqa: E402
from tsq.providers import PROVIDER_VOLUME_UNIT, normalize_volume  # noqa: E402
from tsq.strategy import EqualWeight  # noqa: E402
from tsq.walkforward import purged_kfold, walk_forward  # noqa: E402


def _mk(n=120, px=4.0, seed=1, vol=5e6):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n)
    close = px * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return canon_frame(pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": close * 1.001, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": np.full(n, float(vol)),
        "amount": close * vol,
    }), "sh510300")


def _cal(d):
    return pd.DatetimeIndex(sorted(d.index.get_level_values("date").unique()))


# ==========================================================================
# 致命 1  逐标的按位置索引取 bar → 短数据标的被"提前"拿到未来行情
# ==========================================================================
class TestCalendarAlignment:
    def test_short_series_does_not_leak_future(self):
        """
        构造 B 从第 40 根才有数据。修复前：data['B'].iloc[0] 会拿到
        B 的**第 0 行**（真实日期是 calendar[40]），即 40 个交易日的未来。
        """
        a = _mk(n=120, seed=1)
        b_full = _mk(n=80, seed=2)
        # 截断 B 使其只对应 calendar 的后 80 天
        cal_a = _cal(a)
        cal_b = _cal(b_full)
        b = b_full.copy()
        # 强制让 B 的日期从 cal_a[40] 开始
        shift = pd.DatetimeIndex([cal_a[40 + i] for i in range(len(cal_b))])
        b.index = pd.MultiIndex.from_arrays([shift, b.index.get_level_values("ticker")],
                                            names=["date", "ticker"])
        data = {"sh510300": a, "sh510500": b}
        eng = CourtEngine(data, cal_a, initial_cash=100_000.0)
        # B 在 calendar[0..39] 应无行情
        assert eng._bar_at("sh510500", 0) is None or \
            pd.isna(eng._bar_at("sh510500", 0)["close"]), \
            "B 在 calendar[0] 不应有 bar（修复前会拿到其第 0 行 = 未来）"
        assert eng._missing_bars.get("sh510500", 0) >= 40

    def test_aligned_bar_date_matches_calendar(self):
        d = _mk(n=60)
        cal = _cal(d)
        eng = CourtEngine({"sh510300": d}, cal, initial_cash=100_000.0)
        for i in (0, 25, 59):
            bar = eng._bar_at("sh510300", i)
            assert bar is not None
            assert pd.Timestamp(eng._plain["sh510300"].index[i]) == cal[i]


# ==========================================================================
# 致命 2  守恒律是同义反复 —— 注入真实记账 bug 后必须能报警
# ==========================================================================
class TestConservationActuallyDetects:
    def test_detects_injected_cash_bug(self):
        """
        这是最关键的一条：注入「每笔买入少扣 100 元」的真实 bug，
        修复前违规数为 0（断言恒等），修复后必须>0。
        """
        d = _mk(n=200, seed=3)
        cal = _cal(d)
        eng = CourtEngine({"sh510300": d}, cal, initial_cash=500_000.0)

        # 在 _execute 之后偷偷改现金 —— 模拟一个记账 bug
        original = eng._execute

        def buggy(signals, i, cash, pos, entry_date, fills, rejected, violations, ts):
            new_cash, rows = original(signals, i, cash, pos, entry_date, fills,
                                      rejected, violations, ts)
            return new_cash - 100.0 * len(fills), rows   # 现金被偷偷扣掉

        eng._execute = buggy                             # type: ignore[method-assign]
        r = eng.run(EqualWeight(universe=["sh510300"], rebalance_every=10))
        assert r.fills, "应当有成交"
        assert r.violations, "注入现金记账 bug 后必须产生守恒律/台账违规"


# ==========================================================================
# 致命 3  PSR/DSR 单位不一致
# ==========================================================================
class TestSharpeUnits:
    def test_psr_not_saturated_for_weak_strategy(self):
        """年化 SR=0.5、n=500 日：修复前 PSR=1.0，修复后必须显著小于 1。"""
        from tsq import metrics as M
        assert M.psr(0.5, 500) < 0.999

    def test_units_conversion_is_consistent(self):
        from tsq import metrics as M
        # 周期口径 0.03 与年化 0.03*sqrt(252) 应给出相同 PSR
        a = M.psr(0.03, 500, annualized=False)
        b = M.psr(0.03 * np.sqrt(252), 500, annualized=True)
        assert abs(a - b) < 1e-9


# ==========================================================================
# 致命 4  _rowwise_corr 分子分母支撑集不一致
# ==========================================================================
class TestRowwiseCorrSupportSet:
    def test_matches_scipy_when_support_differs(self):
        """A 满 5 点、B 只有 3 点：修复前 0.2236，正确值 0.5。"""
        from scipy.stats import spearmanr
        idx = pd.Index([0])
        a = pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 5.0]], index=idx)
        b = pd.DataFrame([[1.0, 2.0, 3.0, np.nan, np.nan]], index=idx)
        got = float(_rowwise_corr(a, b, min_n=3).iloc[0])
        exp = float(spearmanr([1, 2, 3], [1, 2, 3])[0])
        assert abs(got - exp) < 1e-6, f"{got} != {exp}"

    def test_valid_rule_uses_overlap_count(self):
        idx = pd.Index([0, 1])
        a = pd.DataFrame([[1.0, 2.0, np.nan], [1.0, 2.0, 3.0]], index=idx)
        b = pd.DataFrame([[1.0, np.nan, np.nan], [3.0, 2.0, 1.0]], index=idx)
        out = _rowwise_corr(a, b, min_n=3)
        assert 0 not in out.index, "只有 1 个重叠点的行必须被剔除"


# ==========================================================================
# 致命 5  成交量裁剪在 max_qty==0 时失效
# ==========================================================================
class TestVolumeClip:
    def test_tiny_volume_rejects_instead_of_full_fill(self):
        """日成交 500 份 ×10% = 50 份 < 1 手：必须拒单，不能全额成交。"""
        d = _mk(n=80, seed=4, vol=500.0)      # 极小成交量
        cal = _cal(d)
        eng = CourtEngine({"sh510300": d}, cal, initial_cash=500_000.0,
                          volume_participation=0.10)
        r = eng.run(EqualWeight(universe=["sh510300"], rebalance_every=5))
        total_bought = sum(f.qty for f in r.fills if f.side == "BUY")
        assert total_bought == 0, f"成交量不足时应拒单，实际买入 {total_bought}"


# ==========================================================================
# 致命 6  成交量单位跨源混用（腾讯「手」vs 新浪「股」）
# ==========================================================================
class TestVolumeUnit:
    def test_unit_declared(self):
        assert PROVIDER_VOLUME_UNIT["tencent"] == "lot"
        assert PROVIDER_VOLUME_UNIT["sina"] == "share"

    def test_normalize_multiplies_lots(self):
        df = pd.DataFrame({"volume": [4958544.0]})
        out = normalize_volume(df, "tencent")
        assert abs(out["volume"].iloc[0] - 495854400.0) < 1e-3

    def test_share_source_untouched(self):
        df = pd.DataFrame({"volume": [495854381.0]})
        out = normalize_volume(df, "sina")
        assert abs(out["volume"].iloc[0] - 495854381.0) < 1e-3


# ==========================================================================
# 重要  正交化 NaN 传染
# ==========================================================================
class TestOrthogonalizeNaN:
    def test_nan_does_not_spread_across_factors(self):
        idx = pd.date_range("2025-01-02", periods=30)
        cols = list("abcde")
        f1 = pd.DataFrame(np.random.default_rng(0).normal(size=(30, 5)),
                          index=idx, columns=cols)
        f2 = pd.DataFrame(np.random.default_rng(1).normal(size=(30, 5)),
                          index=idx, columns=cols)
        f2.iloc[:10, 0] = np.nan          # 只有 f2 有 NaN
        out = symmetric_orthogonalize({"f1": f1, "f2": f2})
        assert out["f1"].isna().to_numpy().sum() == 0, \
            "f1 不应被 f2 的 NaN 传染"


# ==========================================================================
# 重要  walk_forward 的 anchored 参数曾经无效
# ==========================================================================
class TestWalkForwardAnchored:
    def test_anchored_expands_window(self):
        idx = pd.bdate_range("2024-01-01", periods=600)
        roll = walk_forward(idx, train_len=200, test_len=50, anchored=False)
        anch = walk_forward(idx, train_len=200, test_len=50, anchored=True)
        assert len(roll) == len(anch)
        # rolling 每折训练长度恒定；anchored 逐折变长
        assert len(roll[0].train) == len(roll[-1].train)
        assert len(anch[-1].train) > len(anch[0].train)

    def test_purged_kfold_purges_both_sides(self):
        idx = pd.bdate_range("2024-01-01", periods=1000)
        f = purged_kfold(idx, k=4, lookback=60, horizon=20)
        assert f
        # test 之后的 purge=80 根也应在训练集之外
        one = f[0]
        last_test_pos = 1000 // 4
        n = 1000
        lo, hi = max(0, 0 - 80), min(n, last_test_pos + 80)
        excluded = set(idx[lo:hi])
        assert not (set(one.train) & excluded), "右侧必须同样 purge"
