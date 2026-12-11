# -*- coding: utf-8 -*-
"""
单人操盘的真实风控 —— v2.0 §七。

这里刻意只保留"真正会救你钱"的几条，不做机构排场：
    - 没有 KMS / Secret Manager（你一个人一台机一个账户）
    - 没有 desk / firm 两级开关（公司里就你一个人）
    - 没有秒级行为侧写（日线策略，秒级监控监控的是你的 CPU）

留下的四条，对应的是实际会让人亏钱的路径：
    1. HaltFlag      一个文件 + 定时轮询。进程死了 flag 还在
    2. 绝对金额止损   不是百分比 —— 百分比挡不住连续小亏
    3. 冷静期         治"回撤期改参数"，这是单人最大的系统性风险
    4. 下线判据        跑够 MinTRL 还没达标就该停，而不是再调一轮参数
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = ["HaltFlag", "RiskLimits", "retirement_check", "RETIREMENT_RULES"]


class HaltFlag:
    """
    独立于策略进程的停止开关。

    为什么必须是文件而不是内存变量：策略进程崩了、被 kill 了、OOM 了，
    内存里的 halt 标志就丢了。而一个磁盘上的 flag 文件不会。
    """

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def set(self, reason: str = "manual") -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"halt": True, "reason": reason,
                       "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                      f, ensure_ascii=False)

    def clear(self) -> None:
        if os.path.exists(self.path):
            os.remove(self.path)

    @property
    def halted(self) -> bool:
        return os.path.exists(self.path)

    def reason(self) -> str:
        if not os.path.exists(self.path):
            return ""
        try:
            with open(self.path, encoding="utf-8") as f:
                return json.load(f).get("reason", "")
        except (json.JSONDecodeError, OSError):
            return "unknown"


@dataclass
class RiskLimits:
    """
    Pre-trade 限额。设计原则：**fail-closed** —— 配置缺失即拒绝下单，
    而不是"没配就放行"。
    """
    max_notional_per_order: float = 5_000.0
    max_orders_per_day: int = 3
    max_position_pct: float = 1.0
    # 绝对金额止损 —— 这是心理问题不是风控问题，百分比挡不住连续小亏
    absolute_stop_loss: float = 7_000.0     # 权益跌破此线永久停止
    cooldown_hours: int = 24                # 参数变更冷静期
    allow_leverage: bool = False            # 绝不加杠杆

    def check_order(self, notional: float, orders_today: int) -> tuple[bool, str]:
        if self.max_notional_per_order is None or notional is None:
            return False, "限额未配置 -> fail-closed 拒绝"
        if notional > self.max_notional_per_order:
            return False, f"单笔 {notional:,.0f} 超过上限 {self.max_notional_per_order:,.0f}"
        if orders_today >= self.max_orders_per_day:
            return False, f"当日下单次数已达上限 {self.max_orders_per_day}"
        return True, ""

    def check_equity(self, equity: float) -> tuple[bool, str]:
        if equity <= self.absolute_stop_loss:
            return False, (f"权益 {equity:,.0f} 跌破绝对止损线 "
                           f"{self.absolute_stop_loss:,.0f} —— 永久停止，不问为什么")
        return True, ""


# --------------------------------------------------------------------------
# 策略下线判据 —— v2.0 §4.6
# --------------------------------------------------------------------------
RETIREMENT_RULES = {
    "ic_decay": "滚动 12 个月实盘相对回测 IC 衰减 >40%，且持续 3 个月",
    "min_trl_exceeded": "实盘已跑超过 MinTRL 而夏普仍未达目标下界（MinTRL 反过用来判死）",
    "drawdown_1_5x": "实盘回撤 > 历史最大回撤的 1.5 倍",
    "crowding": "因子拥挤度进入前 10% 分位",
    "turnover_up_alpha_flat": "换手上升 >50% 而 alpha 未同步上升（在噪声里打转）",
}


@dataclass
class RetirementInput:
    live_months: float = 0.0
    ic_live: float | None = None
    ic_backtest: float | None = None
    ic_decay_months: int = 0
    sharpe_live: float | None = None
    sharpe_target: float = 0.5
    min_trl_years: float | None = None
    drawdown_live: float | None = None
    drawdown_hist_max: float | None = None
    crowding_pct: float | None = None          # 0~1
    turnover_change: float | None = None        # 相对变化率
    alpha_change: float | None = None


def retirement_check(x: RetirementInput) -> dict:
    """
    五条下线判据，任一触发即停。
    返回 {should_retire, triggered: [...], reasons: [...]}
    """
    trig, reasons = [], []

    if x.ic_live is not None and x.ic_backtest not in (None, 0):
        decay = 1 - (x.ic_live / x.ic_backtest)
        if decay > 0.40 and x.ic_decay_months >= 3:
            trig.append("ic_decay")
            reasons.append(f"IC 衰减 {decay:.0%} 持续 {x.ic_decay_months} 个月")

    if (x.min_trl_years is not None and x.live_months / 12 >= x.min_trl_years
            and x.sharpe_live is not None and x.sharpe_live < x.sharpe_target):
        trig.append("min_trl_exceeded")
        reasons.append(f"已跑 {x.live_months / 12:.1f} 年 ≥ MinTRL {x.min_trl_years:.1f} 年，"
                       f"夏普 {x.sharpe_live:.2f} < 目标 {x.sharpe_target}")

    if (x.drawdown_live is not None and x.drawdown_hist_max not in (None, 0)
            and abs(x.drawdown_live) > 1.5 * abs(x.drawdown_hist_max)):
        trig.append("drawdown_1_5x")
        reasons.append(f"实盘回撤 {x.drawdown_live:.1%} > 历史最大 {x.drawdown_hist_max:.1%} ×1.5")

    if x.crowding_pct is not None and x.crowding_pct >= 0.90:
        trig.append("crowding")
        reasons.append(f"因子拥挤度 {x.crowding_pct:.0%} 进入前 10%")

    if (x.turnover_change is not None and x.turnover_change > 0.50
            and x.alpha_change is not None and x.alpha_change < 0.10):
        trig.append("turnover_up_alpha_flat")
        reasons.append(f"换手 +{x.turnover_change:.0%} 而 alpha 仅 +{x.alpha_change:.0%}")

    return {"should_retire": bool(trig), "triggered": trig, "reasons": reasons,
            "rules": RETIREMENT_RULES,
            "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
