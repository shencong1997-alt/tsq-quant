# -*- coding: utf-8 -*-
"""评价层测试 —— PSR / DSR / MinTRL / 噪声地板 / Walk-Forward 可行性。"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tsq import metrics as M                    # noqa: E402
from tsq.factor_qc import ic_noise_floor        # noqa: E402
from tsq.research_ledger import ResearchLedger  # noqa: E402
from tsq.walkforward import feasibility, purged_kfold, walk_forward  # noqa: E402


class TestPSRUnits:
    """
    ★ 回归测试：PSR/DSR 的 SR 与 n 必须**同频**。

    曾经的实现把「年化夏普」配「日频样本数」，z 被放大 √252≈15.9 倍，
    导致 PSR 恒等于 1.0 —— 任何策略都显得显著。
    这个测试锁死单位换算，防止回退。
    """

    def test_annualized_and_period_must_differ(self):
        """年化口径必须比"误用周期口径"更保守。"""
        assert M.psr(0.5, 500) < M.psr(0.5, 500, annualized=False)

    def test_psr_is_now_discriminating(self):
        """修正单位后，弱夏普不应再给出 1.0。"""
        assert M.psr(0.5, 500) < 1.0
        assert M.psr(3.0, 500) > M.psr(0.5, 500)

    def test_equivalent_when_already_period_scale(self):
        """若入参本就是周期口径，annualized=False 应保持一致。"""
        assert abs(M.psr(0.03, 500, annualized=False)
                   - M.psr(0.03 * 252 ** 0.5, 500, annualized=True)) < 1e-9

    def test_zero_sharpe_around_half(self):
        assert 0.4 < M.psr(0.0, 500) < 0.6


class TestPSR:
    def test_higher_sharpe_higher_psr(self):
        assert M.psr(2.0, 500) > M.psr(0.5, 500)

    def test_longer_sample_higher_psr(self):
        assert M.psr(1.0, 2000) > M.psr(1.0, 200)


class TestDSR:
    def test_more_trials_lower_dsr(self):
        """多重检验越多缩水越狠 —— 这是 DSR 存在的全部理由。"""
        assert M.dsr(1.0, 500, 1) > M.dsr(1.0, 500, 10)
        assert M.dsr(1.0, 500, 10) >= M.dsr(1.0, 500, 1000) - 1e-12
        assert M.dsr(1.0, 500, 1) > M.dsr(1.0, 500, 1000)

    def test_dsr_kills_moderate_sharpe_under_many_trials(self):
        """
        诚实试验次数会把中等夏普判死 —— "越严谨越不能上线"的机制所在。
        """
        assert M.dsr(0.8, 500, 200) < M.dsr(0.8, 500, 1)
        assert M.dsr(0.8, 500, 200) < 0.30

    def test_n_trials_must_come_from_ledger(self):
        """禁止手填 N=1 —— 验证 ledger 与 dsr 的联动契约。"""
        with tempfile.TemporaryDirectory() as d:
            led = ResearchLedger(os.path.join(d, "l.json"))
            assert led.n_trials == 0
            for i in range(5):
                led.record("backtest", f"s{i}", sharpe=0.5)
            assert led.n_trials == 5
            assert M.dsr(1.0, 500, led.n_trials) < M.dsr(1.0, 500, 1)

    def test_expected_max_sharpe_monotonic(self):
        assert M.expected_max_sharpe(1) == 0.0
        assert M.expected_max_sharpe(10) < M.expected_max_sharpe(1000)


class TestMinTRL:
    def test_weaker_alpha_needs_more_data(self):
        assert M.min_trl(1.0) < M.min_trl(0.3)

    def test_zero_alpha_is_infinite(self):
        assert M.min_trl(0.0) == float("inf")

    def test_typical_magnitude_is_years_not_days(self):
        """
        MinTRL 的单位是**年**（输入为年化夏普），不是交易日。
        Sharpe 0.67（年化 12% / 波动 18%）约需 8 年才能与 0 区分开 ——
        这就是 R1 里那句"1 万本金根本等不起"的量化依据。
        """
        trl = M.min_trl(0.67)
        assert 5 < trl < 15, f"MinTRL={trl:.1f} 年"
        # 换算成交易日
        assert trl * 252 > 1200


class TestNoiseFloor:
    def test_narrow_cross_section_cannot_pass_icir(self):
        """13 只 ETF 的 ICIR 上限约 0.17 —— 数学上达不到 0.30 阈值。"""
        d = ic_noise_floor(13)
        assert d["icir_ceiling_at_ic_0.05"] < 0.30
        assert d["min_cross_for_icir_0.30_at_ic_0.05"] >= 37

    def test_wider_cross_section_helps(self):
        assert ic_noise_floor(500)["icir_ceiling_at_ic_0.05"] > \
               ic_noise_floor(13)["icir_ceiling_at_ic_0.05"]


class TestWalkForward:
    def test_folds_do_not_overlap(self):
        idx = pd.bdate_range("2024-01-01", periods=600)
        for f in walk_forward(idx, train_len=300, test_len=60):
            assert not set(f.train) & set(f.test)

    def test_feasibility_reports_infeasible(self):
        """样本太短必须明确说不可行，而不是默默给出无意义数字。"""
        idx = pd.bdate_range("2024-01-01", periods=800)
        fb = feasibility(idx, lookback=60, horizon=20, k=5)
        assert fb["purge"] == 80
        assert not fb["feasible"]

    def test_purged_kfold_removes_overlap(self):
        idx = pd.bdate_range("2024-01-01", periods=2000)
        for f in purged_kfold(idx, k=5, lookback=60, horizon=20):
            assert not set(f.train) & set(f.test)


class TestConventions:
    def test_sharpe_periods_matters(self):
        assert M.CONVENTIONS.periods == 252
        assert M.CONVENTIONS.win_rate_basis == "period"

    def test_perf_returns_conventions(self):
        rng = np.random.default_rng(1)
        nav = pd.Series(10000 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, 500))))
        p = M.perf(nav)
        assert p["conventions"]["periods"] == 252
        assert 0 <= p["win_rate"] <= 1

    def test_newey_west_se_positive(self):
        r = pd.Series(np.random.default_rng(2).normal(0.0004, 0.01, 500))
        assert M.newey_west_sharpe_se(r) > 0
