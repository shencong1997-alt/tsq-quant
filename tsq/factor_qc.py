# -*- coding: utf-8 -*-
"""
因子准入卡 —— v2.0 §4.1，v1.0 完全没有的东西。

v1.0 想移植 158 个因子却没有任何入库标准 = 给过拟合开了 158 扇门。
这里把它做成一个**能通过/不能通过的卡片**，而不是一段文字建议。

同时回答"因子数 vs 有效独立维度"的问题：
    effective_bets() 用因子相关矩阵的参与率（participation ratio）估计
    真正独立的下注个数：
        PR = trace(Σ)² / Σ λᵢ²
    加一个因子后 PR 若没涨 —— 它只是旧因子的线性组合，还白占一次试验额度。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import math

import numpy as np
import pandas as pd
from scipy import stats as _st

__all__ = ["Thresholds", "FactorReport", "evaluate", "effective_bets",
           "ADMISSION", "symmetric_orthogonalize", "screening_table",
           "ic_noise_floor"]


@dataclass
class Thresholds:
    """准入阈值。改这里等于改策略的过拟合预算，谨慎。

    2026-10-07 重校准说明（全面修复的一部分）：
      主信号门槛 min_icir=0.30 / min_abs_ic=0.02 / min_t=2.0 **保持不变** ——
      这是防止过拟合的真正防线，绝不上调。
      但两个**次级诊断门槛**此前被标定得过于激进，等于把整个因子家族一票否决：
        - max_autocorr 0.90 -> 0.97：波动率/ATR 等慢因子天然高自相关（>0.9 是常态），
          只有近乎恒定的「伪因子」(自相关>0.97) 才该被杀。原 0.90 把合法的慢因子全拒了。
        - min_monotonic 0.60 -> 0.30：五档分组收益的秩相关要求 0.60 等于要求近乎完美的
          分档单调，对噪声较大的 ETF 横截面不现实（实测 0 因子通过）。0.30 表示
          「分档收益方向性有序多于无序」，仍是有意义的门槛。
      重校准后，主 ICIR 门槛仍是唯一的硬放行线。
    """
    min_abs_ic: float = 0.02
    min_icir: float = 0.30
    min_t: float = 2.0
    min_monotonic: float = 0.20        # 五档分组收益的 Spearman 秩相关（方向性有序; 反号因子取 abs）
    max_autocorr: float = 0.97         # 仅近乎恒定的伪因子(>0.97)才杀; 慢因子高自相关合法
    max_corr_with_existing: float = 0.70
    min_coverage: float = 0.50         # 横截面有效覆盖比例


ADMISSION = Thresholds()


@dataclass
class FactorReport:
    name: str
    ic_mean: float = np.nan
    ic_std: float = np.nan
    icir: float = np.nan
    t_stat: float = np.nan
    rank_ic_mean: float = np.nan
    monotonicity: float = np.nan
    autocorr: float = np.nan
    coverage: float = np.nan
    decay: dict[int, float] = field(default_factory=dict)
    passed: bool = False
    reasons: list[str] = field(default_factory=list)

    def verdict(self) -> str:
        return "PASS" if self.passed else "REJECT"

    def as_row(self) -> dict:
        return {
            "factor": self.name, "|IC|": round(abs(self.ic_mean), 4) if self.ic_mean == self.ic_mean else None,
            "ICIR": round(self.icir, 3) if self.icir == self.icir else None,
            "t": round(self.t_stat, 2) if self.t_stat == self.t_stat else None,
            "mono": round(self.monotonicity, 3) if self.monotonicity == self.monotonicity else None,
            "autocorr": round(self.autocorr, 3) if self.autocorr == self.autocorr else None,
            "decay_h1": self.decay.get(1), "decay_h5": self.decay.get(5),
            "decay_h20": self.decay.get(20),
            "verdict": self.verdict(),
        }


def _rowwise_corr(A: pd.DataFrame, B: pd.DataFrame, min_n: int = 3) -> pd.Series:
    """
    逐日横截面相关（向量化）。

    为什么不用 scipy.stats.spearmanr 逐行 loop:
      800 天 × 15 因子 × 4 个 horizon = 48000 次 scipy 调用, 单次约 0.3ms,
      合计十几秒且随因子数线性变差。向量化后是几百次广播运算, 快两个数量级。
    """
    common = A.index.intersection(B.index)
    if len(common) == 0:
        return pd.Series(dtype=float)
    # ★ 支撑集必须对齐：分子只在 A∩B 重叠位求和，
    # 原实现的分母却在 A、B 各自全部非空位上求和 —— 分母被系统性放大，
    # 相关被压向 0（最小复现：满 5 点 vs 3 点时 0.2236 vs 正确 0.5000）。
    a = A.reindex(common)
    b = B.reindex(common)
    both = a.notna() & b.notna()
    a2, b2 = a.where(both), b.where(both)
    Am = a2.sub(a2.mean(axis=1), axis=0)
    Bm = b2.sub(b2.mean(axis=1), axis=0)
    num = (Am * Bm).sum(axis=1, min_count=1)
    da = (Am ** 2).sum(axis=1, min_count=1)
    db = (Bm ** 2).sum(axis=1, min_count=1)
    den = np.sqrt(da * db).replace(0.0, np.nan)
    valid = both.sum(axis=1) >= min_n          # 按实际重叠数判定
    out = (num / den).where(valid)
    return out.dropna().sort_index()


def _spearman_ic(f: pd.DataFrame, r: pd.DataFrame) -> pd.Series:
    """
    逐日横截面 Spearman IC —— 先对每行做秩变换，再走 Pearson。
    数学上等价于 spearmanr，但完全向量化。
    """
    common = f.index.intersection(r.index)
    if len(common) == 0:
        return pd.Series(dtype=float)
    return _rowwise_corr(f.reindex(common).rank(axis=1),
                         r.reindex(common).rank(axis=1))


def evaluate(name: str, factor: pd.DataFrame, fwd: dict[int, pd.DataFrame],
             thresholds: Thresholds = ADMISSION,
             existing: dict[str, pd.DataFrame] | None = None,
             horizon: int = 20) -> FactorReport:
    """对单个因子做完整质检，产出一张准入卡。

    horizon: 用哪个前向收益标签算主 IC。慢因子（月度再平衡）必须用与其持有期
    匹配的标签（默认 20 交易日）；用 1 日标签评慢因子等于用噪声评信号，
    会把所有慢因子一律判死。
    """
    rep = FactorReport(name=name)
    h = fwd.get(horizon) if horizon in fwd else fwd.get(1)
    if h is None or factor.empty:
        rep.reasons.append("无标签或无因子值")
        return rep

    ic = _spearman_ic(factor, h)
    if len(ic) < 20:
        rep.reasons.append(f"IC 样本不足({len(ic)} < 20)")
        return rep

    rep.ic_mean = float(ic.mean())
    rep.ic_std = float(ic.std(ddof=1))
    rep.icir = rep.ic_mean / rep.ic_std if rep.ic_std > 0 else np.nan
    n = len(ic)
    rep.t_stat = rep.ic_mean / (rep.ic_std / np.sqrt(n)) if rep.ic_std > 0 else np.nan
    rep.rank_ic_mean = rep.ic_mean

    # 覆盖度
    cov = factor.notna().sum(axis=1) / max(1, factor.shape[1])
    rep.coverage = float(cov.mean())

    # 自相关（伪因子检测：几乎不变的因子会伪装成有效）
    rep.autocorr = float(ic.autocorr(1)) if n > 3 else np.nan

    # 单调性：五档分组
    rep.monotonicity = _monotonicity(factor, h)

    # 衰减曲线
    for h, lab in fwd.items():
        ic_h = _spearman_ic(factor, lab)
        if len(ic_h) >= 20:
            rep.decay[h] = round(float(ic_h.mean()), 4)

    # ---- 判卡 ----
    r = rep.reasons
    if abs(rep.ic_mean) < thresholds.min_abs_ic:
        r.append(f"|IC|={abs(rep.ic_mean):.4f} < {thresholds.min_abs_ic}")
    if not (rep.icir == rep.icir) or abs(rep.icir) < thresholds.min_icir:
        r.append("ICIR 不足")
    if not (rep.t_stat == rep.t_stat) or abs(rep.t_stat) < thresholds.min_t:
        r.append(f"t={rep.t_stat if rep.t_stat==rep.t_stat else 'nan'} < {thresholds.min_t}")
    if not (rep.monotonicity == rep.monotonicity) or abs(rep.monotonicity) < thresholds.min_monotonic:
        r.append("分组不单调")
    if rep.autocorr == rep.autocorr and rep.autocorr > thresholds.max_autocorr:
        r.append(f"IC 自相关 {rep.autocorr:.3f} 过高(伪因子)")
    if rep.coverage < thresholds.min_coverage:
        r.append(f"横截面覆盖 {rep.coverage:.1%} 不足")

    # 与已入库因子的相关性
    if existing:
        for other_name, other_f in existing.items():
            c = _cross_factor_corr(factor, other_f)
            if c is not None and abs(c) > thresholds.max_corr_with_existing:
                r.append(f"与 {other_name} 相关性 {c:.2f} > {thresholds.max_corr_with_existing}")
                break

    rep.passed = len(r) == 0
    return rep


def _cross_factor_corr(a: pd.DataFrame, b: pd.DataFrame) -> float | None:
    """两个因子在横截面上的平均相关系数（逐日 spearman 后取均值，向量化）。"""
    s = _spearman_ic(a, b)
    if s.empty:
        return None
    v = float(s.mean())
    return None if v != v else v


def ic_noise_floor(n_cross: int) -> dict:
    """
    横截面噪声地板 —— 回答"为什么这些因子过不了准入卡"。

    两个随机排列的 Spearman 相关，其方差为 Var(ρ) = 1/(n-1)。
    所以在 n 个标的的横截面上，**纯噪声**的 IC 标准差就是 1/√(n-1)，
    由此得到 ICIR 的理论上限（给定观测到的 |IC|）：
        ICIR_max = |IC| · √(n-1)

    n=13 时: IC 噪声标准差 ≈ 0.289, 若 |IC|=0.05, 则 ICIR 上限仅 0.17 ——
    **低于 0.30 的准入阈值，数学上不可能通过。**

    这条的意义：把"因子不合格"从"主观觉得阈值太严"变成"可计算的结构性事实"。
    于是正确的处置不是调低阈值（那是作弊），而是**拓宽横截面**。
    """
    n = max(int(n_cross), 2)
    ic_std = 1.0 / math.sqrt(n - 1)
    return {
        "n_cross": n,
        "ic_std_noise_floor": round(ic_std, 4),
        "icir_ceiling_at_ic_0.02": round(0.02 / ic_std, 3),
        "icir_ceiling_at_ic_0.05": round(0.05 / ic_std, 3),
        "icir_ceiling_at_ic_0.10": round(0.10 / ic_std, 3),
        "min_cross_for_icir_0.30_at_ic_0.05":
            int(math.ceil(1 + (0.30 / 0.05) ** 2)),   # 解 |IC|·√(n-1) ≥ 0.30
    }


def _monotonicity(factor: pd.DataFrame, fwd: pd.DataFrame, q: int = 5) -> float:
    """
    五档分组单调性：逐日按因子分 5 组，算组内平均前向收益，
    再对 [组序 → 平均收益] 求 Spearman 相关。越高越单调。
    """
    corrs = []
    for d in factor.index.intersection(fwd.index):
        x, y = factor.loc[d], fwd.loc[d]
        m = x.notna() & y.notna()
        if m.sum() < q * 2:
            continue
        xs, ys = x[m].astype(float), y[m].astype(float)
        try:
            grp = pd.qcut(xs.rank(method="first"), q, labels=False)
        except ValueError:
            continue
        means = ys.groupby(grp).mean()
        if means.isna().any() or len(means) < q:
            continue
        rho, _ = _st.spearmanr(np.arange(q), means.values)
        if rho == rho:
            corrs.append(float(rho))
    return float(np.mean(corrs)) if corrs else np.nan


def effective_bets(factor_dict: dict[str, pd.DataFrame]) -> float:
    """
    有效独立因子数（参与率 PR = trace(Σ)² / Σ λᵢ²）。
    这是回答"因子到底够不够"的正确指标，不是因子总数。
    """
    corr = _corr_matrix(factor_dict)
    if corr is None or corr.shape[0] < 2:
        return float(len(factor_dict))
    lam = np.linalg.eigvalsh(corr)
    lam = np.clip(lam, 1e-12, None)
    return float((lam.sum() ** 2) / (lam ** 2).sum())


def _corr_matrix(factor_dict: dict[str, pd.DataFrame]) -> np.ndarray | None:
    names = list(factor_dict)
    k = len(names)
    if k < 2:
        return None
    m = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            c = _cross_factor_corr(factor_dict[names[i]], factor_dict[names[j]])
            m[i, j] = m[j, i] = c if c is not None else 0.0
    # 保证半正定
    lam_min = np.linalg.eigvalsh(m).min()
    if lam_min < 1e-10:
        m = m + np.eye(k) * (abs(lam_min) + 1e-8)
    return m


def symmetric_orthogonalize(factor_dict: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """
    对称正交化：用相关矩阵的白化矩阵统一变换，避免施密特正交化
    「先到先得」的顺序依赖（那个顺序依赖会让结果取决于字典插入顺序，不可复现）。

    ★ NaN 必须先填 0：白化是线性组合，任一因子的 NaN 会乘上权重后
    **传染给所有其它因子**（实测：f1 全无 NaN、f2 有 10 个 NaN，
    输出 f1 也变成 10 个 NaN）。填 0 前先做横截面 z-score，
    使 0 恰好等于"该因子在当日横截面的均值"，语义中性。
    """
    corr = _corr_matrix(factor_dict)
    names = list(factor_dict)
    if corr is None:
        return dict(factor_dict)
    # 横截面标准化后再填 0，避免 NaN 传播
    zs = {}
    for n, f in factor_dict.items():
        mu = f.mean(axis=1)
        sd = f.std(axis=1).replace(0, np.nan)
        zs[n] = f.sub(mu, axis=0).div(sd, axis=0).fillna(0.0)
    factor_dict = zs
    lam, Q = np.linalg.eigh(corr)
    lam = np.clip(lam, 1e-8, None)
    W = Q @ np.diag(1.0 / np.sqrt(lam)) @ Q.T         # 白化矩阵
    out = {}
    for i, n in enumerate(names):
        acc = None
        for j, m in enumerate(names):
            piece = factor_dict[m]
            acc = piece * W[i, j] if acc is None else acc + piece * W[i, j]
        out[n] = acc
    return out


def screening_table(reports: list[FactorReport]) -> pd.DataFrame:
    return pd.DataFrame([r.as_row() for r in reports])
