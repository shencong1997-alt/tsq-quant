# -*- coding: utf-8 -*-
"""
不变量测试 —— v2.0 §八 里「便宜到几乎白送但不能没有」的那几条。

不依赖网络: 全部用合成 fixture。
"""
from __future__ import annotations


import pandas as pd
import pytest

from tsq.core import (CanonError, DataStaleError, assert_canon, canon_frame,
                      check_freshness, trading_lag_days)

SYM = "sh510300"


def _mk(**over) -> pd.DataFrame:
    base = {
        "date": ["2026-09-28", "2026-09-29", "2026-09-30"],
        "open": [3.90, 3.92, 3.95],
        "high": [3.95, 3.98, 4.00],
        "low": [3.88, 3.90, 3.93],
        "close": [3.93, 3.96, 3.99],
        "volume": [1e7, 1.1e7, 1.2e7],
        "amount": [4e7, 4.4e7, 4.8e7],
    }
    base.update(over)
    return pd.DataFrame(base)


class TestCanon:
    def test_happy_path(self):
        df = canon_frame(_mk(), SYM)
        assert list(df.columns) == ["open", "high", "low", "close",
                                    "volume", "amount", "adj_factor", "turnover"]
        assert list(df.index.names) == ["date", "ticker"]
        assert len(df) == 3
        assert df["adj_factor"].eq(1.0).all()

    # --- 六条硬断言逐一验证 ---

    def test_negative_price_dropped(self):
        """AKShare 已知 bug: 600734 出现过 open=-0.13 / close=-0.53"""
        df = canon_frame(_mk(close=[3.93, -0.53, 3.99]), SYM)
        assert len(df) == 2, "负价格行必须被剔除"

    def test_adj_factor_nonpositive_dropped(self):
        """这条单独兜底: 复权因子非正会让整段价格不可信"""
        raw = _mk()
        raw["adj_factor"] = [1.0, 0.0, 1.0]
        df = canon_frame(raw, SYM)
        assert len(df) == 2

    def test_high_must_cover_oc(self):
        df = canon_frame(_mk(high=[3.95, 3.00, 4.00]), SYM)   # high 低于 open/close
        assert len(df) == 2

    def test_low_must_cover_oc(self):
        df = canon_frame(_mk(low=[3.88, 3.99, 3.93]), SYM)    # low 高于 open/close
        assert len(df) == 2

    def test_dup_primary_key_deduped(self):
        raw = pd.concat([_mk(), _mk().iloc[[-1]]], ignore_index=True)
        df = canon_frame(raw, SYM)
        assert df.index.get_level_values("date").duplicated().sum() == 0

    def test_chinese_columns_normalized(self):
        raw = pd.DataFrame({
            "日期": ["2026-09-30"], "开盘": [3.95], "收盘": [3.99],
            "最高": [4.00], "最低": [3.93], "成交量": [1.2e7],
            "成交额": [4.8e7], "换手率": [1.2],
        })
        df = canon_frame(raw, SYM)
        assert "date" not in df.columns and "open" in df.columns
        assert df["turnover"].iloc[0] == pytest.approx(1.2)

    def test_assert_raises_on_missing_column(self):
        df = canon_frame(_mk(), SYM).drop(columns=["amount"])
        with pytest.raises(CanonError):
            assert_canon(df, SYM)

    def test_dtype_enforced(self):
        df = canon_frame(_mk(), SYM)
        for c in ("open", "high", "low", "close", "volume", "amount", "adj_factor"):
            assert df[c].dtype == "float64"

    def test_empty_frame_raises(self):
        with pytest.raises(CanonError):
            assert_canon(canon_frame(pd.DataFrame(), SYM), SYM)


class TestFreshness:
    def test_stale_raises(self):
        df = canon_frame(_mk(), SYM)
        with pytest.raises(DataStaleError):
            check_freshness(df, SYM, max_lag_days=0,
                            today=pd.Timestamp("2026-12-31"))

    def test_market_consensus_suppresses_holiday_false_alarm(self):
        """
        国庆假期的核心用例: 单个标的滞后 7 个自然日会误报,
        但只要它与市场共识日期对齐, 就应判定为休市而非过期。
        """
        df = canon_frame(_mk(), SYM)
        consensus = pd.Timestamp("2026-09-30")
        check_freshness(df, SYM, max_lag_days=0,
                        today=pd.Timestamp("2026-10-07"),
                        market_last_bar=consensus)      # 不应抛异常

    def test_trading_lag_uses_workdays(self):
        """国庆一周: 自然日 7 天, 交易日应明显更少"""
        natural = (pd.Timestamp("2026-10-07") - pd.Timestamp("2026-09-30")).days
        trading = trading_lag_days(pd.Timestamp("2026-09-30"),
                                   pd.Timestamp("2026-10-07"))
        assert natural == 7
        assert trading < natural, "交易日滞后必须小于自然日"
