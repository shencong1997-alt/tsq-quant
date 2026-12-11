# -*- coding: utf-8 -*-
"""
策略层 —— v2.0 §三 L2。

所有策略只实现一个契约:
    on_bar(feeds: dict[str, TruncatedFeed], cash, pos) -> list[Signal]

策略**只说"我要多少"**（目标权重），不许碰下单 —— wondertrader 的洞察。
这一条让同一个策略文件可以分别喂给回测引擎和信号推送，无需改一行。

feeds 是截断视图，策略在语言层面看不到未来 —— 这里不需要"记得不要偷看"，
而是根本拿不到。
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from .core import Signal

__all__ = ["Strategy", "EqualWeight", "MinVolRotation", "CrossSectionFactor",
           "MultiFactorRotation", "STRATEGIES"]


class Strategy(ABC):
    #: 再平衡周期（交易日）。策略层只声明，不负责执行
    rebalance_every: int = 20

    def __init__(self, **params):
        self.params = params
        self._last_rebal: pd.Timestamp | None = None
        self._bar_count = 0
        self.exclude_cash_like = bool(params.get("exclude_cash_like", True))
        self.exclude_cross_asset = bool(params.get("exclude_cross_asset", False))

    def should_rebalance(self, ts: pd.Timestamp) -> bool:
        self._bar_count += 1
        if self._bar_count == 1:
            self._last_rebal = ts
            return True
        if self.rebalance_every <= 1:
            return True
        if self._bar_count % self.rebalance_every == 0:
            self._last_rebal = ts
            return True
        return False

    def _eligible(self, symbols: list[str]) -> list[str]:
        """
        选池过滤。**默认剔除类现金标的**，原因见 core.is_cash_like。

        这是基类收口而不是各子类自行处理，因为漏掉它不会报错，
        只会让策略静默退化成持有货币基金 —— 这类 bug 在回测里表现为
        "收益低"，极难被发现。
        """
        from .core import classify_etf, is_cash_like
        out = []
        for s in symbols:
            if self.exclude_cash_like and is_cash_like(s):
                continue
            if self.exclude_cross_asset and classify_etf(s).value in (
                    "ETF_CROSS_BORDER", "ETF_COMMODITY"):
                continue
            out.append(s)
        return out

    @staticmethod
    def _normalize(weights: dict[str, float]) -> dict[str, float]:
        tot = sum(abs(w) for w in weights.values())
        if tot <= 0:
            return {}
        return {k: v / tot for k, v in weights.items()}

    def _bar_ts(self, feeds: dict) -> pd.Timestamp | None:
        for f in feeds.values():
            if len(f) > 0:
                return f.dates[-1]
        return None

    def on_bar(self, feeds: dict, cash: float, pos: dict) -> list[Signal]:
        """
        基类把「再平衡节拍」收口在这里，子类只实现 _signals。

        为什么必须收口：若每个子类各自判断是否调仓，一旦漏判就会退化成每日交易，
        佣金直接吃掉全部收益 —— 而且这种 bug 在回测里表现为"收益略低"，
        不会报错，极难发现。
        """
        ts = self._bar_ts(feeds)
        if ts is None:
            return []
        if not self.should_rebalance(ts):
            return []
        return self._signals(feeds, cash, pos, ts)

    @abstractmethod
    def _signals(self, feeds: dict, cash: float, pos: dict,
                 ts: pd.Timestamp) -> list[Signal]:
        ...


class EqualWeight(Strategy):
    """
    基准策略。它的存在意义不是赚钱，而是**作为一个必须被打败的对手**。
    跑不赢等权基准的策略不配上线。
    """

    def __init__(self, universe: list[str] | None = None, **kw):
        super().__init__(**kw)
        self.universe = universe
        self.rebalance_every = kw.get("rebalance_every", 20)

    def _signals(self, feeds, cash, pos, ts) -> list[Signal]:
        syms = self._eligible(self.universe or list(feeds))
        for s in syms:
            if s in feeds and len(feeds[s]) > 0:
                ts = feeds[s].dates[-1]
                break
        if ts is None:
            return []
        w = self._normalize({s: 1.0 for s in syms})
        return [Signal(ts, s, ww) for s, ww in w.items()]


class MinVolRotation(Strategy):
    """
    **跨资产低波动配置（Cross-Asset Low-Vol Allocation）**。

    ⚠️ 定位澄清（v2.0 §1.3 R1 检验结论）：
    该策略在含黄金/纳指/债券等跨资产标的的池子里，收益**几乎全部来自
    "每期挑当前最安静的资产类别"的 beta 择时**，而非可独立验证的「低波因子 alpha」。
    把它当「低波因子策略」卖是误导。正确的定位是**资产配置 / 风险平价风格**，
    与等权基准对比时应明确其本质是跨资产轮动。

    保留它是因为：作为「跨资产配置基线」它仍有研究价值 —— 尤其当池子
    拓宽到 ≥40 只跨资产标的后，它的真实属性（哪类资产在阶段性强势）才看得清。
    """

    def __init__(self, lookback: int = 60, topk: int = 1,
                 universe: list[str] | None = None,
                 exclude_cross_asset: bool = False, **kw):
        super().__init__(**kw)
        self.lookback = int(lookback)
        self.topk = int(topk)
        self.universe = universe
        self.exclude_cross_asset = bool(exclude_cross_asset)
        self.rebalance_every = kw.get("rebalance_every", 20)

    def _signals(self, feeds, cash, pos, ts) -> list[Signal]:
        vols: dict[str, float] = {}
        pool = self._eligible(self.universe or list(feeds))
        for sym in pool:
            f = feeds.get(sym)
            if f is None:
                continue
            if len(f) < self.lookback + 2:
                continue
            px = f.close
            if len(px) < self.lookback + 1:
                continue
            r = px.pct_change().iloc[-self.lookback:]
            v = float(r.std() * np.sqrt(252))
            if not np.isnan(v) and v > 0:
                vols[sym] = v
            ts = f.dates[-1]
        if not vols or ts is None:
            return []
        ranked = sorted(vols.items(), key=lambda kv: kv[1])[: self.topk]
        w = self._normalize({s: 1.0 for s, _ in ranked})
        return [Signal(ts, s, ww, meta={"vol": vols[s]}) for s, ww in w.items()]


class CrossSectionFactor(Strategy):
    """
    横截面多因子选股（ETF 版）—— 真正回答「因子太少」的落地。

    与 MinVol 的本质区别：
      MinVol 是「按资产类别轮动」(beta 择时)；本策略是「在同一横截面上按因子
      打分排序选 Top-K」(cross-sectional selection)。即使池子里混有跨资产标的，
      打分依据的是**因子相对排名**而非「谁最安静」，因此不会被单一强势资产类别
      主导。

    因子来源：pipeline 里经过正交化 + 准入卡的因子集合（factor_scores）。
    未通过准入卡的因子不会进来 —— 从机制上防止「堆因子刷参数」。
    """

    def __init__(self, factor_scores: dict[str, pd.DataFrame] | None = None,
                 topk: int = 3, universe: list[str] | None = None,
                 exclude_cross_asset: bool = False, **kw):
        super().__init__(**kw)
        self.factor_scores = factor_scores or {}
        self.topk = int(topk)
        self.universe = universe
        self.exclude_cross_asset = bool(exclude_cross_asset)
        self.rebalance_every = kw.get("rebalance_every", 20)

    def _signals(self, feeds, cash, pos, ts) -> list[Signal]:
        if not self.factor_scores:
            return []
        syms = [s for s in self._eligible(self.universe or list(feeds)) if s in feeds]
        if not syms:
            return []

        score = pd.Series(0.0, index=syms)
        used = 0
        for fname, fdf in self.factor_scores.items():
            if ts not in fdf.index:
                continue
            row = fdf.loc[ts].reindex(syms)
            z = (row - row.mean()) / (row.std() + 1e-12)
            score = score.add(z.fillna(0.0), fill_value=0.0)
            used += 1
        if used == 0:
            return []
        score = score / used
        picks = score.sort_values(ascending=False).head(self.topk).index.tolist()
        w = self._normalize({s: 1.0 for s in picks})
        return [Signal(ts, s, ww, meta={"score": float(score[s])})
                for s, ww in w.items()]


class MultiFactorRotation(Strategy):
    """
    多因子综合轮动 —— 回答"因子太少"的实际落地。

    用 factor_qc 通过准入卡的因子做横截面综合（等权 z-score），
    因子权重随入库集合自动变化：加一个通过准入卡的因子，这里就多一维。
    未通过准入卡的因子**不会**进来 —— 从机制上防止"堆因子刷参数"。
    """

    def __init__(self, factor_scores: dict[str, pd.DataFrame] | None = None,
                 topk: int = 2, universe: list[str] | None = None,
                 exclude_cross_asset: bool = False, **kw):
        super().__init__(**kw)
        self.factor_scores = factor_scores or {}
        self.topk = int(topk)
        self.universe = universe
        self.exclude_cross_asset = bool(exclude_cross_asset)
        self.rebalance_every = kw.get("rebalance_every", 20)

    def _signals(self, feeds, cash, pos, ts) -> list[Signal]:
        if not self.factor_scores:
            return []

        syms = [s for s in self._eligible(self.universe or list(feeds)) if s in feeds]
        if not syms:
            return []

        score = pd.Series(0.0, index=syms)
        used = 0
        for fname, fdf in self.factor_scores.items():
            if ts not in fdf.index:
                continue
            row = fdf.loc[ts].reindex(syms)
            z = (row - row.mean()) / (row.std() + 1e-12)
            score = score.add(z.fillna(0.0), fill_value=0.0)
            used += 1
        if used == 0:
            return []
        score = score / used
        picks = score.sort_values(ascending=False).head(self.topk).index.tolist()
        w = self._normalize({s: 1.0 for s in picks})
        return [Signal(ts, s, ww, meta={"score": float(score[s])})
                for s, ww in w.items()]


STRATEGIES = {
    "equal_weight": EqualWeight,
    "minvol": MinVolRotation,
    "cross_section": CrossSectionFactor,
    "multifactor": MultiFactorRotation,   # 兼容别名
}
