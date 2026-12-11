# -*- coding: utf-8 -*-
"""
R1 存在性检验 —— v2.0 §1.3 / §4.2, 审计判定的最高优先级风险。

要回答的问题只有一个:
    MinVol L60 Top1 到底是「低波因子 alpha」,
    还是「每期挑当前哪个资产类别最安静」的押注?

判据: 把跨资产标的(黄金 518880 / 纳指 513100)剔除后, 若策略在纯 A 股权益 ETF
      池上仍能显著跑赢等权基准, 则存在性成立; 否则只是 beta 择时。

用法:  python r1_neutralization.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from tsq.fabric import DataFabric
from tsq.universe import (UNIVERSE, ASSET, cross_asset_set, cash_like_set,
                          equity_universe)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CROSS_ASSET = cross_asset_set()              # 跨资产: 与 A 股权益不同 beta 源
CASH_LIKE = cash_like_set()                 # 货币 ETF 参与轮动会污染检验


def load_close() -> pd.DataFrame:
    fabric = DataFabric(ROOT)
    series = {}
    for sym in UNIVERSE:
        p = os.path.join(fabric.raw_dir, f"{sym}.parquet")
        if os.path.exists(p):
            s = pd.read_parquet(p)["close"].droplevel("ticker")
            series[sym] = s
    return pd.DataFrame(series).sort_index().ffill().dropna(how="all")


def backtest(px: pd.DataFrame, lookback: int = 60, rebal: int = 20,
             topk: int = 1, cost: float = 0.0005) -> dict:
    """
    极简 MinVol 轮动回测 —— 故意写得朴素, 只为做对照實驗,
    不作为生产回测器使用 (生产版见 v2.0 的 Court Engine)。
    成交价用当日 close (因为这里只做相对比较, 两边口径一致)。
    """
    ret = px.pct_change()
    vol = ret.rolling(lookback).std() * np.sqrt(252)
    n = len(px)
    nav, prev_w = [1.0], None
    dates = []
    equity = 1.0
    for i in range(lookback, n - 1, rebal):
        row = vol.iloc[i]
        if row.isna().all():
            continue
        picks = row.dropna().nsmallest(topk).index.tolist()
        w = pd.Series(0.0, index=px.columns)
        w[picks] = 1.0 / len(picks)
        # rebal 期内的收益 (不含交易成本的近似)
        seg = px.iloc[i + 1: i + 1 + rebal]
        if seg.empty:
            break
        r = (seg.iloc[-1] / seg.iloc[0] - 1.0)
        port = float((w * r).sum())
        turnover = 0.5 * float((w - (prev_w if prev_w is not None else w)).abs().sum())
        equity *= (1.0 + port - turnover * cost)
        nav.append(equity)
        dates.append(px.index[min(i + rebal, n - 1)])
        prev_w = w
    return {"nav": pd.Series(nav, index=[px.index[lookback]] + dates),
            "final": nav[-1]}


def metrics(nav: pd.Series, label: str) -> dict:
    nav = nav.dropna()
    r = nav.pct_change().dropna()
    periods = 252 / 20                      # 每 20 交易日再平衡 => 年化因子
    ann = nav.iloc[-1] ** (periods / len(r)) - 1 if len(r) else 0.0
    vol = r.std() * np.sqrt(periods)
    sharpe = ann / vol if vol else 0.0
    dd = (nav / nav.cummax() - 1).min()
    return {"label": label, "ann_ret": ann, "vol": vol, "sharpe": sharpe,
            "max_dd": dd, "final": nav.iloc[-1]}


def main():
    px = load_close()
    if px.empty:
        print("无数据, 先跑: python -m tsq.cli fetch --all")
        return
    print(f"数据: {px.index[0].date()} ~ {px.index[-1].date()}, {len(px)} bars, "
          f"{px.shape[1]} 标的\n")

    # 基准: 全池等权 (剔除货币)
    base_pool = [c for c in px.columns if c not in CASH_LIKE]
    # 纯 A 股权益 = 宽基 + 行业 (不含债券/商品/跨境/REIT)
    equity_pool = [c for c in equity_universe() if c in px.columns]
    cross_only = [c for c in CROSS_ASSET if c in px.columns]

    scenarios = {
        "① 全池 (含跨资产)": base_pool,
        "② 纯 A 股权益 (宽基+行业)": equity_pool,
    }
    if len(cross_only) >= 2:
        scenarios["③ 仅跨资产 (对照)"] = cross_only

    rows = []
    for name, pool in scenarios.items():
        if len(pool) < 2:
            continue
        sub = px[pool]
        nav = backtest(sub)["nav"]
        rows.append(metrics(nav, f"{name} · MinVol L60 Top1"))
        # 等权基准
        eq = (sub.pct_change().fillna(0).mean(axis=1) + 1).cumprod()
        rows.append(metrics(eq, f"{name} · 等权基准"))

    if not rows:
        print("数据不足")
        return

    df = pd.DataFrame(rows)
    print(f"{'场景':<32} {'年化':>9} {'波动':>8} {'夏普':>7} {'最大回撤':>10} {'净值':>7}")
    print("-" * 78)
    for _, r in df.iterrows():
        print(f"{r['label']:<32} {r['ann_ret']:>8.2%} {r['vol']:>8.2%} "
              f"{r['sharpe']:>7.2f} {r['max_dd']:>10.2%} {r['final']:>7.2f}")

    # ---- 判定 ----
    print("\n" + "=" * 78)
    try:
        full = df[df.label.str.startswith("①") & df.label.str.contains("MinVol")].iloc[0]
        full_eq = df[df.label.str.startswith("①") & df.label.str.contains("等权")].iloc[0]
        pure = df[df.label.str.startswith("②") & df.label.str.contains("MinVol")].iloc[0]
        pure_eq = df[df.label.str.startswith("②") & df.label.str.contains("等权")].iloc[0]
    except IndexError:
        print("场景不足, 无法判定")
        return

    excess_full = full["sharpe"] - full_eq["sharpe"]
    excess_pure = pure["sharpe"] - pure_eq["sharpe"]
    print(f"全池 超额夏普      : {excess_full:+.2f}")
    print(f"纯 A 股池 超额夏普 : {excess_pure:+.2f}")
    print(f"衰减比例           : {excess_pure / excess_full:.1%}"
          if excess_full else "")

    print("\n【判定】")
    if excess_pure > 0.3 and excess_pure > 0.5 * excess_full:
        print("  ✅ 剔除跨资产后仍有显著超额 => 低波因子可能存在, 可继续")
    elif excess_pure > 0:
        print("  ⚠️ 剔除后超额大幅衰减 => 收益主要来自跨资产 beta 择时, 不是纯因子")
    else:
        print("  ❌ 纯 A 股池上跑输等权 => MinVol Top1 在此池不存在 alpha, 应换主线")
    print("\n注: 此脚本为快速对照, 不含停牌/涨跌停/成交量约束/最低佣金, 仅作存在性粗筛。")


if __name__ == "__main__":
    main()
