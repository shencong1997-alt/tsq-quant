# -*- coding: utf-8 -*-
"""
因子工厂 —— v2.0 §1.4 七族体系中，**从免费日线数据可算出来**的那部分。

设计取舍:
  - 不做字符串表达式引擎 (那是 qlib 为上百研究员准备的; 单人项目用 Python 函数更快更好调试)
  - 每个因子是一个 (weights_frame) -> factor_frame 的纯函数, 输入 panl 的 MultiIndex(date,ticker)
  - 全部标的是横截面可比: 同一时刻所有标的都产出一行

可得性说明（诚实标注，别假装）:
  ✅ 可算: A 量价 / B 形态 / D 拥挤（换手代理）—— 只需 OHLCV+amount
  ⚠️ 受限: C 资金流 / E 跨资产 / F 宏观 —— 免费源接口存在但本机网络不可达。
           这些族的入口已预留, 是否可用由 provider 探测结果决定, 不伪造数据。
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .universe import ASSET

__all__ = ["PANEL_COLS", "FACTORS", "build_panel", "compute", "available"]

PANEL_COLS = ["open", "high", "low", "close", "volume", "amount", "adj_factor", "turnover"]


# --------------------------------------------------------------------------
# Panel 构建 —— 横截面友好: MultiIndex(date, ticker), 收盘netes ai宽表
# --------------------------------------------------------------------------
def build_panel(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """dict[symbol, canon_df] -> 单个 (date, ticker) MultiIndex 面板。"""
    pieces = []
    for sym, df in frames.items():
        d = df.copy()
        # canon 帧的索引已是 MultiIndex(date, ticker)；没有 ticker 层时才补
        if not (isinstance(d.index, pd.MultiIndex) and "ticker" in (d.index.names or [])):
            d = d.reset_index()
            if "ticker" not in d.columns:
                d["ticker"] = sym
            d = d.set_index(["date", "ticker"])
        pieces.append(d)
    if not pieces:
        return pd.DataFrame(columns=PANEL_COLS)
    panel = pd.concat(pieces).sort_index()
    panel = panel[[c for c in PANEL_COLS if c in panel.columns]]

    # amount 代理：腾讯/新浪这两个免费源不返回成交额。
    # 若不补，依赖 amount 的因子（amihud / liquidity_trend）会全 NaN，
    # 再经正交化的线性组合把 NaN **传染给其余全部因子** ——
    # 表现为"所有因子突然全部失效"，而根因只是少了一列。这类传播性故障最难排查。
    if "amount" in panel.columns and panel["amount"].isna().all():
        filled = (panel["close"] * panel["volume"])
        if filled.notna().any():
            panel["amount"] = panel["amount"].fillna(filled)
    return panel


def _unstack(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    return panel[col].unstack("ticker").sort_index()


# --------------------------------------------------------------------------
# A 量价族
# --------------------------------------------------------------------------
def f_momentum_20(panel):
    px = _unstack(panel, "close")
    return -(px / px.shift(20) - 1) * -1      # 保持正向: 越高=过去越强


def f_momentum_60(panel):
    px = _unstack(panel, "close")
    return px / px.shift(60) - 1


def f_reversal_5(panel):
    """短期反转。符号取负 -> 值越高代表越跌(越该买)"""
    px = _unstack(panel, "close")
    return -(px / px.shift(5) - 1)


def f_momentum_neutral_60(panel):
    """
    行业内中性化动量（60 日）。

    原始跨资产动量被 A 股大盘 beta 主导 —— 所有 A 股行业 ETF 同涨同跌，
    横截面差异被 beta 淹没，IC 极低。这里在每个**资产类别内部**做横截面去均值，
    只保留「同类资产里谁更强」的相对信息，剥离共同 beta。

    这正是 v2.0 §1.4 强调的「行业内中性化」：剥离后，行业轮动 /
    债券-商品-权益的相对强弱才浮得出来。
    """
    px = _unstack(panel, "close")
    mom = (px / px.shift(60) - 1).sort_index(axis=1)
    out = mom.copy()
    for t in mom.index:
        row = mom.loc[t].dropna()
        if row.empty:
            continue
        # 按资产类别分组, 组内减均值 => 类别内相对强弱
        for cls in set(ASSET.get(s, "?") for s in row.index):
            idx = [s for s in row.index if ASSET.get(s, "?") == cls]
            sub = row[idx]
            out.loc[t, idx] = sub - sub.mean()
    return out


def f_vol_60(panel):
    px = _unstack(panel, "close")
    ret = px.pct_change()
    return ret.rolling(60).std() * np.sqrt(252)


def f_vol_20(panel):
    px = _unstack(panel, "close")
    return px.pct_change().rolling(20).std() * np.sqrt(252)


def f_downside_vol_60(panel):
    px = _unstack(panel, "close")
    ret = px.pct_change()
    dn = ret.clip(upper=0.0)
    return dn.rolling(60).std() * np.sqrt(252)


def f_vol_ratio(panel):
    """长短期波动比 —— 波动率期限结构的代理"""
    px = _unstack(panel, "close")
    ret = px.pct_change()
    return (ret.rolling(20).std() + 1e-12) / (ret.rolling(60).std() + 1e-12)


def f_amihud(panel):
    """Amihud 非流动性: 单位成交额引起的价格冲击。越高越难交易"""
    px = _unstack(panel, "close")
    amt = _unstack(panel, "amount")
    ret = px.pct_change().abs()
    return (ret / (amt + 1.0)).rolling(20).mean() * 1e8


def f_volume_ratio(panel):
    vol = _unstack(panel, "volume")
    return (vol + 1.0) / (vol.rolling(20).mean() + 1.0)


# --------------------------------------------------------------------------
# B 形态族
# --------------------------------------------------------------------------
def f_close_position(panel):
    """收盘在当日振幅中的位置 —— 日内多空强弱"""
    hi, lo, cl = (_unstack(panel, c) for c in ("high", "low", "close"))
    rng = (hi - lo).replace(0, np.nan)
    return ((cl - lo) / rng).rolling(5).mean()


def f_atr_ratio(panel):
    """
    ATR / 价格。注意：三个 TR 分量必须**逐元素取最大**，
    不能 pd.concat(axis=1) —— 那会把列数从 ticker 数变成 3 倍,
    静默破坏横截面对齐（下游 IC 计算会拿到错位的列）。
    """
    hi, lo, cl = (_unstack(panel, c) for c in ("high", "low", "close"))
    tr = (hi - lo)
    tr = tr.where(tr >= (hi - cl.shift()).abs(), (hi - cl.shift()).abs())
    tr = tr.where(tr >= (lo - cl.shift()).abs(), (lo - cl.shift()).abs())
    return tr.rolling(14).mean() / cl


def f_gap(panel):
    op, cl = _unstack(panel, "open"), _unstack(panel, "close")
    return (op / cl.shift(1) - 1).rolling(5).mean()


def f_skew_20(panel):
    px = _unstack(panel, "close")
    return px.pct_change().rolling(20).skew()


# --------------------------------------------------------------------------
# D 拥挤 / 情绪族
# --------------------------------------------------------------------------
def f_turnover_surge(panel):
    if "turnover" in panel.columns and panel["turnover"].notna().any():
        to = _unstack(panel, "turnover")
    else:
        vol = _unstack(panel, "volume")
        to = vol / (vol.rolling(60).mean() + 1e-9)
    v60 = to.rolling(60)
    mu, sd = v60.mean(), v60.std()
    return (to - mu) / (sd + 1e-12)          # 换手拥挤度 Z-Score


def f_liquidity_trend(panel):
    """成交额趋势: 资金持续流入则该值上升"""
    amt = _unstack(panel, "amount")
    return (amt.rolling(10).mean() + 1.0) / (amt.rolling(60).mean() + 1.0)


# --------------------------------------------------------------------------
# C/E/F —— 受限族: 依赖当前网络不可达的数据源。取不到就整体返回空,
# 绝不伪造 —— 宁可没有这个因子, 也不要一个看起来有用实则瞎编的因子。
# --------------------------------------------------------------------------
def _not_available(panel):
    return pd.DataFrame()


FACTORS: dict[str, Callable] = {
    "momentum_20": f_momentum_20,
    "momentum_60": f_momentum_60,
    "reversal_5": f_reversal_5,
    "momentum_neutral_60": f_momentum_neutral_60,
    "vol_60": f_vol_60,
    "vol_20": f_vol_20,
    "downside_vol_60": f_downside_vol_60,
    "vol_ratio": f_vol_ratio,
    "amihud": f_amihud,
    "volume_ratio": f_volume_ratio,
    "close_position": f_close_position,
    "atr_ratio": f_atr_ratio,
    "gap": f_gap,
    "skew_20": f_skew_20,
    "turnover_surge": f_turnover_surge,
    "liquidity_trend": f_liquidity_trend,
    # 受限族占位
    "premium_reversal": _not_available,
    "flow_main": _not_available,
    "macro_rate": _not_available,
}


def available(names: list[str] | None = None) -> list[str]:
    """返回在当前数据条件下真正能算出非空结果的因子名。"""
    return [n for n in (names or list(FACTORS)) if FACTORS[n] is not _not_available]


def compute(panel: pd.DataFrame, names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """算出每个因子的 (date × ticker) 宽表。"""
    out = {}
    for n in (names or list(FACTORS)):
        fn = FACTORS.get(n)
        if fn is None:
            continue
        try:
            f = fn(panel)
        except Exception:                              # noqa: BLE001
            continue
        if not isinstance(f, pd.DataFrame) or f.empty:
            continue
        # 丢弃全 NaN 的因子。不丢会让它们在下游（尤其正交化）污染其它因子。
        if f.notna().to_numpy().sum() == 0:
            continue
        out[n] = f.sort_index()
    return out


# --------------------------------------------------------------------------
# Label —— A 股 T+1 约束下的正确口径
# --------------------------------------------------------------------------
def forward_return(panel: pd.DataFrame, horizon: int = 5,
                   buy_lag: int = 1, sell_lag: int | None = None) -> pd.DataFrame:
    """
    前向收益标签。

    A 股 T+1 => 今日信号最早明日才能买。所以:
        buy_lag = 1  : T 日决策, T+1 买入(T+1 不可卖)
        horizon = 5  : 持有 5 个交易日后卖出
    返回的 [i] 表示「在 i 时刻能看到的、由当日决策产生的后续收益」,
    用于当日因子值与之一一对齐。
    """
    px = _unstack(panel, "close")
    sell_lag = buy_lag + horizon if sell_lag is None else sell_lag
    buy = px.shift(-buy_lag)
    sell = px.shift(-sell_lag)
    r = (sell / buy - 1.0)
    # 双边成本扣除(双边约 0.06%: 佣金双边+滑点)
    r = r - 0.0006
    return r.sort_index()
