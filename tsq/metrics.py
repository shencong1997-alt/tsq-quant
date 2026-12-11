# -*- coding: utf-8 -*-
"""
绩效指标与防过拟合统计量。

v2.0 §4.7 的 ConventionRegistry 在这里落地为「口径常量 + 强制打印」，
而不是一个注册系统（单人单引擎时注册系统是负担）。

必须补的自有指标（quantstats 不提供、但恰恰是判断"是不是运气"的唯一工具）:
    PSR      Probabilistic Sharpe Ratio
    DSR      Deflated Sharpe Ratio（需 research_ledger 的试验次数 N）
    MinTRL   最小可证伪样本长度

Sharpe 口径的坑（v1.0 没写清）:
    - periods: 日频 252，月频 12，加密 365。传错全盘错
    - rf:      是**年化**口径，不是每期。且 3 年样本里中国无风险利率从
               ~2.5% 降到 ~1.5%，用单一常数是错的 -> 支持序列 rf
    - Newey-West: 重叠样本下夏普标准误被低估，PSR/DSR 的输入 SR 必须先校正
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["CONVENTIONS", "perf", "newey_west_sharpe_se", "psr", "dsr",
           "min_trl", "compare_vs_benchmark"]


@dataclass(frozen=True)
class Conventions:
    """
    指标口径。所有对外数字必须带上这份口径，否则跨引擎对比全是废话。
    """
    periods: int = 252                 # 年化因子（日频）
    rf_annual: float = 0.015           # 无风险利率（年化）—— 中国近年区间 1.5%~2.5%
    compound: bool = True
    var_method: str = "gaussian"       # gaussian | historical
    win_rate_basis: str = "period"     # period(周期口径) | trade(成交口径)
    sharpe_adjust: str = "newey_west"  # none | newey_west


CONVENTIONS = Conventions()


def perf(nav: pd.Series, bench: pd.Series | None = None,
         conv: Conventions = CONVENTIONS,
         rf_series: pd.Series | None = None) -> dict:
    """
    标准绩效打包。nav 为权益曲线（不是收益率序列）。
    """
    nav = nav.dropna()
    if len(nav) < 3:
        return {"error": "样本不足"}
    r = nav.pct_change().dropna()
    n = len(r)

    # 年化
    total = float(nav.iloc[-1] / nav.iloc[0] - 1)
    ann = float((nav.iloc[-1] / nav.iloc[0]) ** (conv.periods / n) - 1)
    vol = float(r.std(ddof=1) * math.sqrt(conv.periods))

    # 无风险：支持随时间变化的序列（3 年样本用单一常数是错的）
    if rf_series is not None:
        rf_per = rf_series.reindex(r.index).ffill().fillna(conv.rf_annual) / conv.periods
        excess = r - rf_per
    else:
        excess = r - conv.rf_annual / conv.periods

    sharpe = float(excess.mean() / excess.std(ddof=1) * math.sqrt(conv.periods)) \
        if excess.std(ddof=1) > 0 else 0.0

    downside = excess.clip(upper=0)
    dstd = float(downside.std(ddof=1) * math.sqrt(conv.periods))
    sortino = float(excess.mean() * conv.periods / dstd) if dstd > 0 else 0.0

    dd = (nav / nav.cummax() - 1.0)
    max_dd = float(dd.min())
    calmar = float(ann / abs(max_dd)) if max_dd < 0 else 0.0

    # gaussian 用参数法（正态分位数），historical 用经验分位数 —— 原实现两个分支相同
    if conv.var_method == "gaussian":
        var95 = float(r.mean() + _norm_ppf(0.05) * r.std(ddof=1))
    else:
        var95 = float(np.percentile(r, 5))
    cvar = float(r[r <= np.percentile(r, 5)].mean()) if len(r) else 0.0

    res = {
        "n_periods": n,
        "total_return": total,
        "ann_return": ann,
        "ann_vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "var95": var95,
        "cvar95": cvar,
        "win_rate": float((r > 0).mean()),      # 周期口径！不是成交胜率
        "conventions": {
            "periods": conv.periods, "rf_annual": conv.rf_annual,
            "compound": conv.compound, "var_method": conv.var_method,
            "win_rate_basis": conv.win_rate_basis,
        },
    }
    if bench is not None:
        res.update(compare_vs_benchmark(nav, bench, conv))
    return res


def compare_vs_benchmark(nav: pd.Series, bench: pd.Series,
                         conv: Conventions = CONVENTIONS) -> dict:
    """相对基准的指标。回测跑赢基准是最低要求，不是成就。"""
    b = bench.reindex(nav.index).ffill().dropna()
    a = nav.reindex(b.index).ffill()
    ra, rb = a.pct_change().dropna(), b.pct_change().dropna()
    idx = ra.index.intersection(rb.index)
    ra, rb = ra.loc[idx], rb.loc[idx]
    act = ra - rb
    te = float(act.std(ddof=1) * math.sqrt(conv.periods))
    ir = float(act.mean() * conv.periods / te) if te > 0 else 0.0
    beta = float(np.cov(ra, rb)[0][1] / np.var(rb, ddof=1)) if rb.var(ddof=1) > 0 else 0.0
    alpha = float(ra.mean() - beta * rb.mean()) * conv.periods
    return {"information_ratio": ir, "tracking_error": te,
            "beta": beta, "alpha_ann": alpha}


# --------------------------------------------------------------------------
# Newey-West —— 重叠样本下夏普标准误的校正
# --------------------------------------------------------------------------
def newey_west_sharpe_se(returns: pd.Series, periods: int = 252,
                         lag: int | None = None, annualized: bool = True) -> float:
    """
    夏普标准误。默认返回**年化口径**，与 perf() 的 sharpe 同量纲 ——
    否则拿周期 SE 去年化夏普会得到荒谬的 t 值（实测 17.5 vs 正确 1.14）。
    """
    """
    夏普比的标准误。重叠/自相关的收益序列会把普通标准误压低，
    导致 PSR/DSR 过于乐观 —— 那是自己骗自己。
    """
    x = np.asarray(returns.dropna(), dtype=float)
    n = len(x)
    if n < 10:
        return float("nan")
    L = lag if lag is not None else int(math.floor(4 * (n / 100) ** (2 / 9)))
    mu, sd = x.mean(), x.std(ddof=1)
    if sd == 0:
        return float("nan")
    sr = mu / sd
    # gamma_v
    gam0 = np.var(x, ddof=1)
    gam = [gam0]
    for v in range(1, L + 1):
        # np.mean 已按 (n-v) 归一，即无偏自协方差估计
        g = np.mean((x[v:] - mu) * (x[:-v] - mu))
        gam.append(g)
    var_mu = gam0 / n
    for v in range(1, L + 1):
        w = 1 - v / (L + 1)
        var_mu += 2 * w * gam[v] / n
    # delta method
    # Delta method: Var(SR) ≈ (1 + SR²/2) · Var(μ) / σ²
    se_p = math.sqrt(max((1 + 0.5 * sr ** 2) * var_mu / (sd ** 2), 0.0))
    return float(se_p * math.sqrt(periods) if annualized else se_p)


# --------------------------------------------------------------------------
# PSR / DSR / MinTRL
# --------------------------------------------------------------------------
def _norm_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def psr(sharpe: float, n: int, skew: float = 0.0, kurt: float = 3.0,
        benchmark_sr: float = 0.0, periods: int = 252,
        annualized: bool = True) -> float:
    """
    Probabilistic Sharpe Ratio。

    ★ 单位必须一致：Bailey 的公式要求 SR 与 n **同频**。
    若传入年化夏普却配日频样本数，z 会被放大 √252 ≈ 15.9 倍 ——
    实测年化 SR=0.57 / n=800 日时，错误口径给出 PSR=1.0000，
    正确口径（转周期）为 0.8526。这会让几乎任何策略都显得"显著"。

    默认 annualized=True 表示入参 sharpe 是年化的，内部自动转成周期口径。
    """
    if n < 3:
        return float("nan")
    sr_p = sharpe / math.sqrt(periods) if annualized else sharpe
    bm_p = benchmark_sr / math.sqrt(periods) if annualized else benchmark_sr
    denom = math.sqrt(max(1 - skew * sr_p + (kurt - 1) / 4 * sr_p ** 2, 1e-12))
    z = (sr_p - bm_p) * math.sqrt(n - 1) / denom
    return float(_norm_cdf(z))


def _norm_ppf(p: float) -> float:
    """标准正态分位数。优先 scipy；无 scipy 时用 Acklam 有理逼近（精度 ~1e-9）。"""
    if not (0 < p < 1):
        return float("nan")
    try:
        from scipy.stats import norm as _n      # noqa: PLC0415
        return float(_n.ppf(p))
    except Exception:                            # noqa: BLE001
        pass
    # Acklam's inverse normal CDF
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def expected_max_sharpe(n_trials: int, var_sr: float = 1.0) -> float:
    """
    多重检验下的期望最大夏普 (Bailey & López de Prado 2014):

        SR* = sqrt(V) * [(1-γ)·Φ⁻¹(1 - 1/N) + γ·Φ⁻¹(1 - 1/(N·e))]

    γ = Euler–Mascheroni ≈ 0.5772。N=1 时退化为 0（无多重检验）。
    """
    if n_trials <= 1:
        return 0.0
    g = 0.5772156649015329
    e = math.e
    term1 = (1 - g) * _norm_ppf(1 - 1.0 / n_trials)
    term2 = g * _norm_ppf(1 - 1.0 / (n_trials * e))
    return float(math.sqrt(max(var_sr, 0.0)) * (term1 + term2))


def dsr(sharpe: float, n: int, n_trials: int, skew: float = 0.0, kurt: float = 3.0,
        var_sr: float = 1.0, periods: int = 252, annualized: bool = True) -> float:
    """
    Deflated Sharpe Ratio。

    n_trials 必须来自 research_ledger，**禁止手填**：
      填 1 是自欺欺人；填真实值，很多策略会立刻不合格 —— 而后者才是真相。

    var_sr 是各次试验夏普的**方差**（年化口径）；内部会一并转换到周期尺度，
    保证 sr0 与 sr 同频。
    """
    if n < 3 or n_trials < 1:
        return float("nan")
    sr_p = sharpe / math.sqrt(periods) if annualized else sharpe
    var_p = var_sr / periods if annualized else var_sr
    sr0 = expected_max_sharpe(n_trials, var_p)
    denom = math.sqrt(max(1 - skew * sr_p + (kurt - 1) / 4 * sr_p ** 2, 1e-12))
    z = (sr_p - sr0) * math.sqrt(n - 1) / denom
    return float(_norm_cdf(z))


def min_trl(sharpe: float, skew: float = 0.0, kurt: float = 3.0,
            target_sr: float = 0.0, confidence: float = 0.95) -> float:
    """
    最小可证伪样本长度：要在给定置信度下区分「真实 SR=sharpe」和「SR=target_sr」，
    至少需要多少个周期。用法是**双向的**：
      - 上线前：算出需要多久，不够就别上线
      - 上线后：跑够了还没达到目标，**反过来就是下线的判据**
    """
    if sharpe <= target_sr:
        return float("inf")
    z = 1.6448536269514722 if abs(confidence - 0.95) < 1e-9 else \
        {0.90: 1.2815515655446004, 0.99: 2.3263478740408408}.get(confidence, 1.6448536269514722)
    num = (1 - skew * sharpe + (kurt - 1) / 4 * sharpe ** 2)
    return float(1 + num * (z / (sharpe - target_sr)) ** 2)
