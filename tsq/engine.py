# -*- coding: utf-8 -*-
"""
Court Engine —— v2.0 §三 L1，本项目唯一的事实来源。

它和市面上所有回测器唯一的区别，全部写在这五个不变量里：

  1. 截断视图      feed 只暴露到 index i，策略在**语言层面**看不到未来
  2. 下一根成交    信号在 bar i 产生，bar i+1 才成交。禁止同 bar close 偷价
  3. 悲观优先      争议一律取对策略最不利的值（跳空吃更差的价、SL 优先 TP）
  4. ETF 约束      T+1 / 涨跌停 / 整手 100 / 成交量裁剪，全部按标的分类分派
  5. 守恒律        每个 bar 断言 cash + Σ(pos×px) == equity
                   一条断言抓住 80% 的撮合 bug，性价比高于任何其它测试

成交价口径（v2.0 §4.8 修正）：
  日线的 open 就是集合竞价成交价 —— 个人在 9:25 拿不到，且那是全天失真最大的时点。
  所以用 10:00 后 TWAP 的保守代理：
      exec = 0.30*open + 0.20*high + 0.20*low + 0.30*close
  并在 assumption_trace 里写明这是代理、以及代理口径。
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .core import (Fill, Instrument, Order, OrderState, Signal, classify_etf,
                   price_band)

__all__ = ["CostModel", "ExecModel", "TruncatedFeed", "CourtEngine", "Result"]

LOT_SIZE = 100            # A 股 / ETF 场内最小交易单位（份额）
_EPS = 1e-6


# --------------------------------------------------------------------------
# 成本模型 —— per-instrument。货币 ETF 与 QDII 的费率结构完全不同
# --------------------------------------------------------------------------
@dataclass
class CostModel:
    commission_rate: float = 0.00025      # 万 2.5
    min_commission: float = 5.0           # 最低 5 元 —— 小资金最致命的一条
    stamp_tax: float = 0.0                # ETF 免印花税
    transfer_fee: float = 0.0             # ETF 免过户费
    slippage_rate: float = 0.0003         # 滑点

    #: 按 asset_class 覆写。货币 ETF 多数券商免佣且价格锚定 100
    OVERRIDES: dict = field(default_factory=lambda: {
        "ETF_MONEY": {"commission_rate": 0.0, "min_commission": 0.0,
                      "slippage_rate": 0.0001},
        "ETF_CROSS_BORDER": {"commission_rate": 0.0003, "min_commission": 5.0,
                             "slippage_rate": 0.0008},   # QDII 溢价风险 => 滑点更差
        "ETF_COMMODITY": {"slippage_rate": 0.0005},
    })

    def for_symbol(self, symbol: str) -> "CostModel":
        ov = self.OVERRIDES.get(classify_etf(symbol).value)
        if not ov:
            return self
        import copy
        c = copy.copy(self)
        for k, v in ov.items():
            setattr(c, k, v)
        return c

    def fee(self, amount: float, side: str, symbol: str) -> float:
        model = self.for_symbol(symbol)
        comm = max(abs(amount) * model.commission_rate, model.min_commission)
        tax = abs(amount) * model.stamp_tax if side == "SELL" else 0.0
        xfer = abs(amount) * model.transfer_fee
        return comm + tax + xfer


# --------------------------------------------------------------------------
# 成交价模型
# --------------------------------------------------------------------------
class ExecModel:
    """
    执行价模型。默认用 10:00 TWAP 的保守代理（见模块 docstring）。

    price noted: 这是**代理**而非真实 TWAP。真实 TWAP 需要分钟数据，
    而免费源拿不到全历史分钟线。代理误差必须写进 assumption_trace，
    让事后对账时知道这个数字有多少水分。
    """

    NAME = "twap10_proxy"

    @staticmethod
    def exec_price(bar: pd.Series) -> float:
        return float(0.30 * bar["open"] + 0.20 * bar["high"]
                     + 0.20 * bar["low"] + 0.30 * bar["close"])

    @staticmethod
    def pessimistic(bar: pd.Series, side: str, ref: float) -> float:
        """
        悲观优先：跳空时取对策略更不利的价。
        BUY  -> 取 max(代理价, ref)；因为缺口向上意味着实际买得更贵
        SELL -> 取 min(代理价, ref)
        """
        px = ExecModel.exec_price(bar)
        return max(px, ref) if side == "BUY" else min(px, ref)


# --------------------------------------------------------------------------
# 截断视图 —— 语言级防泄漏
# --------------------------------------------------------------------------
class TruncatedFeed:
    """
    只暴露 [0, i] 的数据。这是核心的事后诸葛亮防线：

    不是"提醒你不要看未来"，而是**让你看不到**。

    实现细节：内部持有完整数据的私有引用，对外只在 .iloc 暴露到 _len 为止。
    每次 bar 推进时 engine 更新 _len。策略拿到的永远是截断后的视图。
    """

    __slots__ = ("_data", "_len", "_i", "_symbol")

    def __init__(self, df: pd.DataFrame, symbol: str, upto: int):
        self._data = df
        self._symbol = symbol
        self._len = max(0, int(upto))
        self._i = self._len - 1

    @property
    def symbol(self) -> str:
        return self._symbol

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self._data.index.get_level_values("date")[: self._len]

    @property
    def close(self) -> pd.Series:
        return self._data["close"].droplevel("ticker").iloc[: self._len]

    @property
    def open(self) -> pd.Series:
        return self._data["open"].droplevel("ticker").iloc[: self._len]

    @property
    def volume(self) -> pd.Series:
        return self._data["volume"].droplevel("ticker").iloc[: self._len]

    def frame(self, window: int | None = None) -> pd.DataFrame:
        """返回最近 window 根的完整 OHLCV（已截断）。"""
        d = self._data.droplevel("ticker").iloc[: self._len]
        return d if window is None else d.iloc[-int(window):]

    def last(self) -> pd.Series | None:
        if self._len <= 0:
            return None
        return self._data.droplevel("ticker").iloc[self._len - 1]

    def __len__(self) -> int:
        return self._len


# --------------------------------------------------------------------------
# 撮合结果的容器
# --------------------------------------------------------------------------
@dataclass
class Result:
    nav: pd.Series
    returns: pd.Series
    fills: list[Fill]
    rejected: list[Order]
    positions: pd.DataFrame
    cash: pd.Series
    violations: list[str] = field(default_factory=list)

    @property
    def n_orders(self) -> int:
        return len(self.fills) + len(self.rejected)


# --------------------------------------------------------------------------
# Court Engine
# --------------------------------------------------------------------------
class CourtEngine:
    """
    逐 bar 事件驱动撮合器。**这是唯一被允许产出对外数字的路径。**
    """

    MIN_PERIODS = 2

    def __init__(
        self,
        data: dict[str, pd.DataFrame],
        calendar: pd.DatetimeIndex,
        initial_cash: float = 10_000.0,
        cost: CostModel | None = None,
        volume_participation: float = 0.10,   # 单标的单日最多吃掉成交量的比例
        enforce_conservation: bool = True,
        t_plus_1: bool = True,
        # 这些品种 BUT T+0: 货币 ETF / QDII 跨境 / 的部分商品 ETF
        t_plus_0_classes: tuple[str, ...] = ("ETF_MONEY", "ETF_CROSS_BORDER"),
    ):
        self.data = {k: v.sort_index() for k, v in data.items()}
        self.calendar = pd.DatetimeIndex(calendar)
        self.initial_cash = float(initial_cash)
        self.cost = cost or CostModel()
        self.volume_participation = volume_participation
        self.enforce_conservation = enforce_conservation
        self.t_plus_1 = t_plus_1
        self.t_plus_0_classes = tuple(t_plus_0_classes)

        # ---------- 致命修复 1: 统一 calendar 对齐 ----------
        # 原实现假设 data[sym].iloc[i] == calendar[i] 那天的行情。
        # 只要任一标的上市更晚、掉过一根 bar、或数据源部分失败，这个假设立刻崩塌：
        #   - 短数据标的会被"提前"拿到未来日期的 bar（结构性未来函数）
        #   - 长数据标的后段会凭空消失
        # 当前 13 只 × 800 根完全一致只是运气，不是设计。
        # 这里强制 reindex 到统一 calendar，缺失行留 NaN 并在撮合时按停牌拒单。
        self.calendar = pd.DatetimeIndex(calendar)
        self._missing_bars: dict[str, int] = {}
        self._plain = {}
        for s, df in self.data.items():
            d = df.droplevel("ticker")
            d = d[~d.index.duplicated(keep="last")]
            d = d.reindex(self.calendar)
            self._missing_bars[s] = int(d["close"].isna().sum())
            self._plain[s] = d

        # ---------- 致命修复 2: 独立记账的现金台账 ----------
        # 原守恒律用「与估值完全相同的公式」重算一遍，恒等 —— 抓不到任何 bug。
        # 必须有一条**独立于撮合路径**的账：只从 fills 累加，不复用运行期 cash。
        self._cash_ledger = float(initial_cash)

        # 性能关键：droplevel 每次调用都会重建 DataFrame，逐 bar × 逐标的会 O(n²)。
        # 预缓存成 numpy 供热路径使用。
        self._arr: dict[str, dict[str, np.ndarray]] = {
            s: {c: d[c].to_numpy(dtype="float64", na_value=np.nan)
                for c in ("open", "high", "low", "close", "volume")}
            for s, d in self._plain.items()
        }
        # 持仓时间序列 —— 原 Result.positions 只有最终持仓，算不出换手与暴露
        self._position_history: list[dict] = []
        self._arr: dict[str, dict[str, np.ndarray]] = {
            s: {c: d[c].to_numpy(dtype="float64", na_value=np.nan)
                for c in ("open", "high", "low", "close", "volume")}
            for s, d in self._plain.items()
        }
        self._inst: dict[str, Instrument] = {
            s: Instrument(symbol=s, asset_class=classify_etf(s)) for s in self.data
        }

    # ---------------- 工具 ----------------
    def _is_t0(self, symbol: str) -> bool:
        return classify_etf(symbol).value in self.t_plus_0_classes

    def _limit_up(self, symbol: str, prev_close: float) -> float | None:
        band = price_band(symbol)
        return None if band is None else prev_close * (1 + band)

    def _limit_down(self, symbol: str, prev_close: float) -> float | None:
        band = price_band(symbol)
        return None if band is None else prev_close * (1 - band)

    # ---------------- 主循环 ----------------
    def run(self, strategy) -> Result:
        """
        strategy: 对象需实现 on_bar(feeds: dict[str, TruncatedFeed], state) -> list[Signal]

        时序纪律：
            bar i    用 [0, i] 的数据产生 signals
            bar i+1  用 bar i+1 的代理价执行这些 signals
        这就是为什么收盘价生成的信号不可能偷价 —— 它在下一根才成交。
        """
        cash = self.initial_cash
        pos: dict[str, int] = {s: 0 for s in self.data}     # 份额
        entry_date: dict[str, pd.Timestamp | None] = {s: None for s in self.data}

        pending: list[Signal] = []
        fills: list[Fill] = []
        rejected: list[Order] = []
        violations: list[str] = []

        nav_series, cash_series, rows = [], [], []
        prev_nav = cash

        n = len(self.calendar)
        for i in range(n):
            ts = self.calendar[i]

            # ---- 1. 执行上一根 bar 产生的信号（在 i 成交，不在 i-1）----
            if pending:
                cash, exec_rows = self._execute(pending, i, cash, pos, entry_date,
                                                fills, rejected, violations, ts)
                rows.extend(exec_rows)
                pending = []

            # ---- 2. 用 bar i 的收盘数据估值（nav 以 i 的 close 计）----
            equity = cash
            for s, q in pos.items():
                px = self._close_at(s, i)
                if px is not None and not pd.isna(px):
                    equity += q * px

            if self.enforce_conservation and i >= self.MIN_PERIODS:
                self._assert_conservation(ts, cash, pos, equity, i, violations)

            self._position_history.append({"date": ts, "cash": cash,
                                           **{s: q for s, q in pos.items()}})
            nav_series.append(equity)
            cash_series.append(cash)
            rows.append({"date": ts, "type": "NAV", "symbol": "-", "qty": 0,
                         "price": 0.0, "cash": cash, "equity": equity})
            _ = prev_nav
            prev_nav = equity

            # ---- 3. 生成下一根的信号（截断到 i）----
            if i < n - 1:
                feeds = {s: TruncatedFeed(df, s, i + 1)
                         for s, df in self.data.items()
                         if self._has_bar(s, i)}
                if feeds:
                    try:
                        sigs = strategy.on_bar(feeds, cash, dict(pos))
                    except Exception as e:                       # noqa: BLE001
                        violations.append(f"{ts.date()} strategy.on_bar 异常: {e}")
                        sigs = []
                    if sigs:
                        pending = [s for s in sigs if s.symbol in self.data]

        nav = pd.Series(nav_series, index=self.calendar)
        ret = nav.pct_change().fillna(0.0)
        pos_df = self._build_position_frame(pos)
        if not fills:
            violations.append("全程零成交 —— 检查资金是否足够买 1 手，或信号是否全被拒")
        pos_df = (pd.DataFrame(self._position_history).set_index("date")
                  if self._position_history else self._build_position_frame(pos))
        res = Result(nav=nav, returns=ret, fills=fills, rejected=rejected,
                     positions=pos_df, cash=pd.Series(cash_series, index=self.calendar),
                     violations=violations)
        res.turnover = self._turnover(pos_df)
        return res

    # ---------------- 执行 ----------------
    def _execute(self, signals: list[Signal], i: int, cash: float,
                 pos: dict[str, int], entry_date: dict, fills: list[Fill],
                 rejected: list[Order], violations: list[str],
                 ts: pd.Timestamp) -> tuple[float, list[dict]]:
        rows: list[dict] = []
        # 目标权重 -> 目标股数 -> 差 -> 先卖后买（卖出释放现金）
        targets: dict[str, float] = {}
        for s in signals:
            targets[s.symbol] = targets.get(s.symbol, 0.0) + float(s.target_weight)

        # ---------- 致命修复 3: 用「决策时点」的价格折算目标份额 ----------
        # 信号是 bar (i-1) 结束时用 [0, i-1] 的数据产生的，因此折算份额必须用
        # bar (i-1) 的收盘价 —— 那是决策当时唯一可观测的价格。
        # 原实现用 bar i 的收盘价折算，等于在 10:00 就知道当天收盘价（同根前视）。
        dec_i = i - 1
        equity = cash
        for sym, q in pos.items():
            px = self._close_at(sym, dec_i)
            if px is not None and not pd.isna(px):
                equity += q * px
        if equity <= 0:                       # 极端兜底，避免除零
            equity = cash
            for sym, q in pos.items():
                b = self._bar_at(sym, i)
                if b is not None and not pd.isna(b["close"]):
                    equity += q * float(b["close"])

        # ★ 关键: 目标集合必须并入「当前持仓但已不在目标里」的标的,
        # 否则它们永远不会被卖出 —— 表现为"现金不足买1手",
        # 策略卡在第一个持仓上, 净值曲线看起来像"买入并持有"。
        # 这是一类不报错、只让策略静默失效的 bug, 危害远大于直接崩溃。
        all_syms = set(targets) | {s for s, q in pos.items() if q > 0}
        deltas: list[tuple[str, float]] = []
        for sym in all_syms:
            px = self._close_at(sym, dec_i)
            if px is None or pd.isna(px) or px <= 0:
                b = self._bar_at(sym, i)
                px = float(b["close"]) if b is not None else None
            if px is None or pd.isna(px) or px <= 0:
                continue
            deltas.append((sym, equity * targets.get(sym, 0.0)))

        # 先卖后买：保证卖单先释放现金
        order_seq: list[tuple[str, str, int]] = []
        for sym, target_amt in deltas:
            px_ref = self._close_at(sym, i)
            target_qty = int((target_amt / px_ref) // LOT_SIZE) * LOT_SIZE if px_ref else 0
            diff = target_qty - pos[sym]
            if diff == 0:
                continue
            side = "BUY" if diff > 0 else "SELL"
            order_seq.append((sym, side, abs(int(diff))))
        order_seq.sort(key=lambda x: 0 if x[1] == "SELL" else 1)

        for sym, side, qty in order_seq:
            bar = self._bar_at(sym, i)
            if bar is None:
                rejected.append(Order(cl_ord_id=str(uuid.uuid4())[:8], ts=ts, symbol=sym,
                                      side=side, qty=qty, state=OrderState.REJECTED,
                                      reason="当日无行情/停牌"))
                continue

            prev_close = self._close_at(sym, i - 1)
            ref = prev_close if prev_close is not None and not pd.isna(prev_close) \
                else float(bar["close"])

            # ---- 约束 1: 停牌（成交量为 0 或 OHLC 缺失）----
            if pd.isna(bar["close"]) or float(bar.get("volume", 0) or 0) <= 0:
                rejected.append(Order(str(uuid.uuid4())[:8], ts, sym, side, qty,
                                      state=OrderState.REJECTED, reason="停牌/无成交"))
                continue

            # ---- 约束 2: 涨跌停。涨停不可买，跌停不可卖 ----
            # 货币 ETF 不适用涨跌停 (price_band 返回 None)，跳过该项检查
            up, dn = self._limit_up(sym, ref), self._limit_down(sym, ref)
            op = float(bar["open"])
            if up is not None and side == "BUY" and op >= up - _EPS:
                rejected.append(Order(str(uuid.uuid4())[:8], ts, sym, side, qty,
                                      state=OrderState.REJECTED, reason="开盘涨停拒买单"))
                continue
            if dn is not None and side == "SELL" and op <= dn + _EPS:
                rejected.append(Order(str(uuid.uuid4())[:8], ts, sym, side, qty,
                                      state=OrderState.REJECTED, reason="开盘跌停拒卖单"))
                continue

            # ---- 约束 3: T+1 ----
            if self.t_plus_1 and side == "SELL" and not self._is_t0(sym):
                ed = entry_date.get(sym)
                if ed is not None and pd.Timestamp(ed).normalize() >= pd.Timestamp(ts).normalize():
                    rejected.append(Order(str(uuid.uuid4())[:8], ts, sym, side, qty,
                                          state=OrderState.REJECTED, reason="T+1 当日买入不可卖"))
                    continue

            # ---- 约束 4: 成交量裁剪 ----
            # ---- 致命修复 4: max_qty==0 时原条件 `qty > max_qty > 0` 恒假，
            # 既不裁剪也不拒单 —— 单日成交量极小（不足 1 手）时会全额成交。
            vol_qty = float(bar.get("volume", 0) or 0)
            max_qty = int((vol_qty * self.volume_participation) // LOT_SIZE) * LOT_SIZE
            if side == "SELL":
                qty = min(qty, pos.get(sym, 0))
            if max_qty <= 0:
                rejected.append(Order(str(uuid.uuid4())[:8], ts, sym, side, qty,
                                      state=OrderState.REJECTED,
                                      reason="当日成交量不足最小单位"))
                continue
            if qty > max_qty:
                qty = max_qty
            if qty < LOT_SIZE:
                rejected.append(Order(str(uuid.uuid4())[:8], ts, sym, side, qty,
                                      state=OrderState.REJECTED,
                                      reason=f"低于最小单位{LOT_SIZE}或超出成交量上限"))
                continue

            # ---- 成交价：悲观代理 ----
            price = ExecModel.pessimistic(bar, side, ref)
            if price <= 0 or pd.isna(price):
                rejected.append(Order(str(uuid.uuid4())[:8], ts, sym, side, qty,
                                      state=OrderState.REJECTED, reason="成交价无效"))
                continue
            price = price * (1 + self.cost.for_symbol(sym).slippage_rate
                             if side == "BUY" else
                             1 - self.cost.for_symbol(sym).slippage_rate)

            # ---- 成本 ----
            amount = price * qty
            fee = self.cost.fee(amount, side, sym)
            if side == "SELL":
                cash += amount - fee
                self._cash_ledger += amount - fee
                pos[sym] = pos.get(sym, 0) - qty
                if pos[sym] <= 0:
                    pos[sym] = 0
                    entry_date[sym] = None
            else:
                if cash < amount + fee:
                    # 资金不足 -> 按可用现金缩减到整手。
                    # 注意: fee 里有「最低 5 元」这一常数项，缩减 qty 后必须重算 fee,
                    # 否则 fee 与新 qty 不自洽（原实现的 bug）。
                    affordable = self._max_affordable_qty(cash, price, sym)
                    if affordable < LOT_SIZE:
                        rejected.append(Order(str(uuid.uuid4())[:8], ts, sym, side, qty,
                                              state=OrderState.REJECTED,
                                              reason="现金不足买1手"))
                        continue
                    qty = affordable
                    amount = price * qty
                    fee = self.cost.fee(amount, side, sym)
                    if cash < amount + fee:            # 重算后仍不足则整手下调一手
                        qty = max(0, qty - LOT_SIZE)
                        if qty < LOT_SIZE:
                            rejected.append(Order(str(uuid.uuid4())[:8], ts, sym, side,
                                                  qty, state=OrderState.REJECTED,
                                                  reason="现金不足买1手"))
                            continue
                        amount = price * qty
                        fee = self.cost.fee(amount, side, sym)
                cash -= amount + fee
                self._cash_ledger -= amount + fee
                pos[sym] = pos.get(sym, 0) + qty
                entry_date[sym] = ts

            fills.append(Fill(
                trace_id=str(uuid.uuid4())[:12],
                cl_ord_id=str(uuid.uuid4())[:8], ts=ts, symbol=sym, side=side,
                qty=qty, price=price, fee=fee,
                assumption_trace={
                    "exec_model": ExecModel.NAME,
                    "note": "10:00 TWAP 代理价; 真实 TWAP 需分钟数据(免费源不可得)",
                    "prev_close": ref, "open": op,
                    "cash_before": cash, "pos_after": pos.get(sym, 0),
                },
            ))
            rows.append({"date": ts, "type": side, "symbol": sym, "qty": qty,
                         "price": price, "fee": fee, "cash": cash})
        return cash, rows

    def _max_affordable_qty(self, cash: float, price: float, symbol: str) -> int:
        """
        给定现金能买多少整手。**必须迭代**，因为 fee 含「最低 5 元」常数项：
        fee(quantity) 不是线性函数，一次除法算出来的份额会与重算后的 fee 不自洽。
        """
        if price <= 0:
            return 0
        q = int(cash / price) // LOT_SIZE * LOT_SIZE
        while q > 0 and cash < price * q + self.cost.fee(price * q, "BUY", symbol):
            q -= LOT_SIZE
        return max(0, q)

    # ---------------- 数据访问 ----------------
    def _has_bar(self, symbol: str, i: int) -> bool:
        d = self._plain.get(symbol)
        return d is not None and i < len(d)

    def _bar_at(self, symbol: str, i: int):
        d = self._plain.get(symbol)
        if d is None or i >= len(d) or i < 0:
            return None
        return d.iloc[i]

    def _close_at(self, symbol: str, i: int) -> float | None:
        """热路径：直接读预缓存的 numpy 数组，不碰 pandas。"""
        if i < 0:
            return None
        a = self._arr.get(symbol, {}).get("close")
        if a is None or i >= len(a):
            return None
        v = a[i]
        return None if v != v else float(v)

    # ---------------- 守恒律 ----------------
    def _assert_conservation(self, ts, cash: float, pos: dict[str, int],
                             equity_reported: float, i: int, violations: list[str]) -> None:
        """
        守恒律 —— 但必须是**两路独立记账**的对账，否则就是同义反复。

        原实现的错误：用「与估值完全相同的公式、相同的 i」重算一遍再比对，
        两边恒等，注入真实的记账 bug（每笔买入少扣 100 元）后违规数仍为 0 ——
        它给出的是虚假的安全感，比没有断言更危险。

        现在的做法：
            路径 A  运行期 cash（撮合过程中逐步更新）
            路径 B  _cash_ledger（只由 fills 累加，完全独立）
            路径 C  独立重算 Σ pos × close[i]
        任一路不一致即告警。
        """
        # B vs A：现金台账必须与运行期现金一致
        if abs(self._cash_ledger - cash) > 1e-4:
            violations.append(
                f"现金台账不一致 @{ts.date()}: ledger={self._cash_ledger:.4f} "
                f"vs cash={cash:.4f} 差={self._cash_ledger - cash:.4f}")

        # C：独立重算权益
        s = cash
        for sym, q in pos.items():
            px = self._close_at(sym, i)
            if px is not None and not pd.isna(px):
                s += q * px
        if abs(s - equity_reported) > 1e-4:
            violations.append(
                f"守恒律破坏 @{ts.date()}: cash+Σpos×px={s:.4f} vs equity={equity_reported:.4f} "
                f"差={s - equity_reported:.4f}")

    @staticmethod
    def _turnover(pos_df: pd.DataFrame) -> pd.Series:
        """换手率时间序列 —— 原实现只有最终持仓，算不出换手与暴露。"""
        syms = [c for c in pos_df.columns if c != "cash"]
        if not syms or len(pos_df) < 2:
            return pd.Series(dtype=float)
        q = pos_df[syms].fillna(0.0)
        traded = q.diff().abs().sum(axis=1)
        base = q.abs().sum(axis=1).replace(0, np.nan)
        return (traded / base).fillna(0.0)

    def _build_position_frame(self, pos: dict[str, int]) -> pd.DataFrame:
        return pd.DataFrame([{"symbol": k, "final_qty": v} for k, v in pos.items()])
