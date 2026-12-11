# -*- coding: utf-8 -*-
"""
样本分割：Walk-Forward + Purged K-Fold(+Embargo) + CPCV。

v2.0 §4.10 指出的可行性约束必须写进代码，而不是写进文档：
    purge  = 特征回看窗口 + 标签跨度
    embargo ≥ 一个标签跨度
    K 的上限由样本长度反算, 不是拍脑袋定 5 折

对 MinVol L60 月频这种情形：特征 60 日 + 持有 20 日 => purge ≥ 80 交易日。
若样本只有 800 根 bar，K=5 会吃掉 500 天做 purge/embargo，
每折训练样本只剩几十天 —— 跑出来的数字毫无意义但看起来很像回事。
所以这里会**明确报告不可行**，而不是默默给你一个漂亮的无意义数字。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["Fold", "walk_forward", "purged_kfold", "feasibility", "cpcv_paths"]


@dataclass
class Fold:
    train: pd.DatetimeIndex
    test: pd.DatetimeIndex
    meta: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (f"Fold(train={len(self.train)}: {self.train[0].date()}~{self.train[-1].date()}, "
                f"test={len(self.test)}: {self.test[0].date()}~{self.test[-1].date()})")


def feasibility(index: pd.DatetimeIndex, lookback: int, horizon: int,
                k: int = 5, min_train: int = 250) -> dict:
    """
    先算「Purged K-Fold 到底可不可行」，再决定要不要跑。
    """
    n = len(index)
    purge = lookback + horizon
    embargo = horizon
    per_fold_cost = purge + embargo
    usable = n - k * per_fold_cost
    train_per_fold = usable / k
    ok = train_per_fold >= min_train
    return {
        "n_bars": n, "lookback": lookback, "horizon": horizon,
        "purge": purge, "embargo": embargo,
        "k": k, "fold_cost": per_fold_cost,
        "total_purge_cost": k * per_fold_cost,
        "train_per_fold_est": round(train_per_fold, 1),
        "min_train_required": min_train,
        "feasible": bool(ok),
        "advice": ("可行" if ok else
                   f"不可行: 样本 {n} 根 bar, K={k} 时每折仅剩 {train_per_fold:.0f} 天训练样本"
                   f"(需 ≥{min_train})。请改为 walk-forward 或降低 K。"),
    }


def walk_forward(index: pd.DatetimeIndex, train_len: int = 500,
                 test_len: int = 120, anchored: bool = False,
                 embargo: int = 0) -> list[Fold]:
    """
    Walk-Forward。两种模式必须显式选择并写理由（v2.0 §4.10）：
        anchored=True  扩展窗口（起点固定）—— 用更多历史, 但早期样本可能与当前体制无关
        anchored=False 滚动窗口（长度固定）—— 更贴近当前体制, 但样本更少

    重拟合频率(step)与调仓频率**解耦**: 这里是年频/半年频重拟合 + 月频调仓。
    """
    idx = pd.DatetimeIndex(index)
    folds = []
    start = 0
    n = len(idx)
    while start + train_len + test_len <= n:
        tr = idx[start: start + train_len]
        te0 = start + train_len
        te = idx[te0: te0 + test_len]
        if embargo:
            tr = tr[: max(0, len(tr) - embargo)]
        if len(tr) > 0 and len(te) > 0:
            folds.append(Fold(train=tr, test=te,
                              meta={"anchored": anchored, "embargo": embargo}))
        # anchored=True  扩展窗口：**起点固定不动**，训练集逐折变长
        # anchored=False 滚动窗口：起点随测试段前移，训练集长度恒定
        # （原实现两者同时增长 = 双重计数，窗口膨胀速度是预期的两倍）
        if anchored:
            train_len += test_len
        else:
            start += test_len
    return folds


def purged_kfold(index: pd.DatetimeIndex, k: int = 5, lookback: int = 60,
                 horizon: int = 20, embargo: int | None = None) -> list[Fold]:
    """
    Purged K-Fold with Embargo（López de Prado）。

    与朴素 K-Fold 的区别在于 test 段两侧会被切掉：
        test 之前的 purge 段：其样本的特征窗口会伸进 test（前向污染）
        test 之后的 embargo 段：其标签期与 test 重叠（后向污染）
    """
    idx = pd.DatetimeIndex(index)
    n = len(idx)
    purge = lookback + horizon
    embargo = horizon if embargo is None else embargo

    edges = np.linspace(0, n, k + 1).astype(int)
    folds = []
    for i in range(k):
        t0, t1 = edges[i], edges[i + 1]
        te = idx[t0:t1]
        if len(te) == 0:
            continue
        # 训练集 = 除 [t0-purge, t1+purge] 之外的所有。
        # ★ 右侧同样要用 purge 而非仅 embargo：test 段之后的样本其
        # **特征回看窗口**会伸回 test（不只是标签期重叠），只切 horizon 会残留污染。
        lo, hi = max(0, t0 - purge), min(n, t1 + purge)
        train_mask = np.ones(n, dtype=bool)
        train_mask[lo:hi] = False
        tr = idx[train_mask]
        if len(tr) < 10:
            continue
        folds.append(Fold(train=tr, test=te,
                          meta={"purge": purge, "embargo": embargo, "k": k}))
    return folds


def cpcv_paths(index: pd.DatetimeIndex, n_groups: int = 6, n_test: int = 2,
               k: int = 5, lookback: int = 60, horizon: int = 20) -> list[list[Fold]]:
    """
    CPCV（组合式 Purged CV）：产生多条不同的测试路径，
    而不是单一路径。单路径 WF 的方差很大 —— 换一个起点结论就可能翻转，
    CPCV 让你看到结论的分布而不是一个点。
    """
    idx = pd.DatetimeIndex(index)
    n = len(idx)
    gsz = max(1, n // n_groups)
    paths = []
    for start in range(0, max(1, n_groups - n_test + 1), max(1, n_groups // max(1, k))):
        grp_ids = [(start + j) % n_groups for j in range(n_test)]
        te_idx = np.concatenate([np.arange(g * gsz, min(n, (g + 1) * gsz)) for g in grp_ids])
        te = idx[np.sort(np.unique(te_idx))]
        purge = lookback + horizon
        mask = np.ones(n, dtype=bool)
        for g in grp_ids:
            lo = max(0, g * gsz - purge)
            hi = min(n, (g + 1) * gsz + horizon)
            mask[lo:hi] = False
        tr = idx[mask]
        if len(tr) > 10 and len(te) > 0:
            paths.append([Fold(train=tr, test=te, meta={"cpcv_groups": grp_ids})])
    return paths
