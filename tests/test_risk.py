# -*- coding: utf-8 -*-
"""风控层测试 —— kill switch / 绝对止损 / 冷静期 / 下线判据。"""
from __future__ import annotations

import os
import sys
import tempfile


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tsq.risk import HaltFlag, RetirementInput, RiskLimits, retirement_check  # noqa: E402


class TestHaltFlag:
    def test_survives_process_death(self):
        """halt 必须在进程之外 —— 进程崩了 flag 还在。"""
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "HALT")
            flag = HaltFlag(p)
            assert not flag.halted
            flag.set("回撤超限")
            assert flag.halted and flag.reason() == "回撤超限"
            # 模拟"进程死亡"：新建实例读同一个文件
            assert HaltFlag(p).halted, "新进程必须能读到 halt 状态"
            HaltFlag(p).clear()
            assert not HaltFlag(p).halted


class TestRiskLimits:
    def test_fail_closed_on_missing_config(self):
        """配置缺失 = 拒绝，而不是放行。"""
        lim = RiskLimits(max_notional_per_order=None)
        ok, _ = lim.check_order(1000, 0)
        assert not ok

    def test_order_caps(self):
        lim = RiskLimits(max_notional_per_order=5000, max_orders_per_day=3)
        assert lim.check_order(6000, 0)[0] is False
        assert lim.check_order(1000, 3)[0] is False
        assert lim.check_order(1000, 0)[0] is True

    def test_absolute_stop_loss_is_absolute_not_pct(self):
        """
        绝对金额止损 —— 这是心理问题不是风控问题。
        百分比挡不住连续小亏。
        """
        lim = RiskLimits(absolute_stop_loss=7000)
        ok, msg = lim.check_equity(6900)
        assert not ok and "永久停止" in msg
        assert lim.check_equity(9000)[0] is True

    def test_no_leverage_by_default(self):
        assert RiskLimits().allow_leverage is False


class TestRetirement:
    def test_ic_decay_triggers(self):
        x = RetirementInput(ic_live=0.012, ic_backtest=0.03, ic_decay_months=3,
                            live_months=12)
        r = retirement_check(x)
        assert r["should_retire"] and "ic_decay" in r["triggered"]

    def test_min_trl_used_in_reverse(self):
        """MinTRL 反过来用：跑够了还没达标就该停。"""
        x = RetirementInput(live_months=96, min_trl_years=8.0,
                            sharpe_live=0.3, sharpe_target=0.5)
        r = retirement_check(x)
        assert r["should_retire"] and "min_trl_exceeded" in r["triggered"]

    def test_healthy_strategy_not_retired(self):
        x = RetirementInput(live_months=12, ic_live=0.035, ic_backtest=0.03,
                            ic_decay_months=0, sharpe_live=1.2,
                            drawdown_live=-0.05, drawdown_hist_max=-0.10)
        assert not retirement_check(x)["should_retire"]

    def test_drawdown_1_5x(self):
        x = RetirementInput(drawdown_live=-0.20, drawdown_hist_max=-0.10)
        assert "drawdown_1_5x" in retirement_check(x)["triggered"]
