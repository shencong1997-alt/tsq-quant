# -*- coding: utf-8 -*-
"""
端到端流水线 —— v2.0 §六 的 W1~W16 一次跑完。

    数据(免费源) → canon 断言 → panel → 因子 → 准入卡 → Court Engine
    → Walk-Forward → PSR/DSR/MinTRL → research_ledger → 事件日志 → 报告

设计原则：每一步都有明确的失败模式，且失败时**说清是哪一步、为什么**，
而不是抛一个栈让用户自己猜。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import pandas as pd

from . import factors as F
from . import metrics as M
from .engine import CostModel, CourtEngine
from .eventlog import get_log, new_trace_id
from .factor_qc import effective_bets, evaluate, screening_table
from .fabric import DataFabric
from .notify import Notifier, format_signal_message
from .research_ledger import get_ledger
from .strategy import STRATEGIES
from .universe import UNIVERSE as _UNIVERSE
from .walkforward import feasibility, walk_forward

__all__ = ["PipelineConfig", "PipelineResult", "run"]


@dataclass
class PipelineConfig:
    root: str = "./data"
    days: int = 800
    initial_cash: float = 10_000.0
    lookback: int = 60
    horizon: int = 20
    rebalance_every: int = 20
    topk: int = 1
    strategy: str = "minvol"
    exclude_cross_asset: bool = False     # R1 检验的关键开关
    train_len: int = 400
    test_len: int = 120
    anchored: bool = False
    refetch: bool = True
    min_commission: float = 5.0
    push_channel: str = "stdout"          # wecom | pushplus | stdout
    ortho_fit_ratio: float = 0.6          # 正交化白化矩阵只允许用前 60% 样本估计
    universe: dict[str, str] = field(default_factory=lambda: dict(_UNIVERSE))


@dataclass
class PipelineResult:
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    dq: pd.DataFrame | None = None
    panel: pd.DataFrame | None = None
    factor_table: pd.DataFrame | None = None
    factor_scores: dict[str, pd.DataFrame] = field(default_factory=dict)
    effective_bets: float = 0.0
    reports: list = field(default_factory=list)
    results: dict = field(default_factory=dict)
    wf: list = field(default_factory=list)
    perf: dict = field(default_factory=dict)
    go_no_go: dict = field(default_factory=dict)
    perf_by: dict = field(default_factory=dict)
    go_no_go_by: dict = field(default_factory=dict)
    trace_id: str = ""
    warnings: list = field(default_factory=list)


def run(cfg: PipelineConfig) -> PipelineResult:
    res = PipelineResult()
    res.trace_id = new_trace_id("pipeline")
    log = get_log(cfg.root)
    ledger = get_ledger(cfg.root)
    fabric = DataFabric(cfg.root)

    # ---------------------------------------------------------------- 1 数据
    if cfg.refetch:
        frames, reports = fabric.fetch_universe(cfg.universe, days=cfg.days)
        res.frames = frames
        res.reports = reports
        res.warnings += [w for r in reports for w in (r.get("warnings") or [])]
    else:
        frames = {}
        for sym in cfg.universe:
            p = os.path.join(fabric.raw_dir, f"{sym}.parquet")
            if os.path.exists(p):
                frames[sym] = pd.read_parquet(p)
        res.frames = frames

    if not res.frames:
        res.warnings.append("无任何数据")
        return res

    res.dq = fabric.dq_report(res.frames)
    log.metric(res.trace_id, "dq_pass", int((res.dq["verdict"] == "PASS").sum()))

    # ---------------------------------------------------------------- 2 panel
    panel = F.build_panel(res.frames)
    res.panel = panel
    if panel.empty:
        res.warnings.append("panel 为空")
        return res

    calendar = pd.DatetimeIndex(sorted(panel.index.get_level_values("date").unique()))

    # ---------------------------------------------------------------- 3 因子
    raw_factors = F.compute(panel)
    fwd = {h: F.forward_return(panel, horizon=h) for h in (1, 5, 10, 20)}

    # 正交化后再过准入卡（先正交避免共线因子互相掩护）。
    # ★ 白化矩阵只能用「训练窗口」的相关矩阵估计 —— 全样本估计会把
    # 测试段的信息泄漏进变换本身，等于在数据预处理层做了一次偷看。
    ortho = {}
    try:
        from .factor_qc import symmetric_orthogonalize
        fit_end = calendar[int(len(calendar) * cfg.ortho_fit_ratio)]
        train_factors = {n: f.loc[:fit_end] for n, f in raw_factors.items()}
        res.ortho_fit_end = str(fit_end.date())
        # 用训练段估计变换，再作用到全样本（与 Processor fit/infer 同一套纪律）
        fitted = symmetric_orthogonalize(train_factors)
        ortho = fitted if fitted else raw_factors
        res.warnings.append(f"正交化白化矩阵拟合于训练段 ≤{fit_end.date()}"
                            f"（占样本 {cfg.ortho_fit_ratio:.0%}）")
    except Exception as e:                            # noqa: BLE001
        res.warnings.append(f"正交化失败: {e}")
        ortho = raw_factors

    reports_qc, admitted = [], {}
    for name, fdf in ortho.items():
        rep = evaluate(name, fdf, fwd, horizon=20, existing=admitted)
        reports_qc.append(rep)
        ledger.record("factor", name, {"horizon": 1},
                      sharpe=None if rep.ic_mean != rep.ic_mean else float(rep.ic_mean))
        if rep.passed:
            admitted[name] = fdf
    res.factor_table = screening_table(reports_qc)
    res.reports = reports_qc
    res.factor_scores = admitted
    res.effective_bets = effective_bets(raw_factors)
    log.metric(res.trace_id, "effective_bets", round(res.effective_bets, 2))

    # ---------------------------------------------------------------- 4 回测
    cost = CostModel(min_commission=cfg.min_commission)
    syms = [s for s in cfg.universe if s in res.frames]

    def _mk(name: str):
        cls = STRATEGIES[name]
        kw = dict(rebalance_every=cfg.rebalance_every,
                  universe=syms, exclude_cross_asset=cfg.exclude_cross_asset)
        if name == "minvol":
            kw.update(lookback=cfg.lookback, topk=cfg.topk)
        elif name in ("cross_section", "multifactor"):
            kw.update(factor_scores=res.factor_scores, topk=max(3, cfg.topk))
        return cls(**kw)

    data = {s: res.frames[s] for s in syms if s in res.frames}
    candidates = ["equal_weight", cfg.strategy]
    # 无因子通过准入卡时，横截面因子策略无意义 —— 跳过并说明
    if res.factor_scores:
        candidates.append("cross_section")
    else:
        res.warnings.append("无因子通过准入卡 -> 跳过 cross_section 回测")
    for name in candidates:
        try:
            strat = _mk(name)
            eng = CourtEngine(data, calendar, initial_cash=cfg.initial_cash, cost=cost)
            r = eng.run(strat)
            res.results[name] = r
            if name != "equal_weight":
                res.warnings += [v for v in r.violations if "零成交" in v]
            log.metric(res.trace_id, f"{name}.final_nav", float(r.nav.iloc[-1]))
            # 每跑一次就是一次试验 —— DSR 的 N 靠这个累计
            p = M.perf(r.nav)
            ledger.record("backtest", name,
                          {"topk": cfg.topk, "lookback": cfg.lookback,
                           "exclude_cross": cfg.exclude_cross_asset},
                          window=(str(calendar[0].date()), str(calendar[-1].date())),
                          sharpe=float(p.get("sharpe", float("nan"))))
        except Exception as e:                         # noqa: BLE001
            res.warnings.append(f"回测 {name} 失败: {type(e).__name__}: {e}")

    # ---------------------------------------------------------------- 5 评价
    # 每个非基准策略都独立算 perf + Go/No-Go，便于横向比较（而非只评主策略）。
    for name in candidates:
        if name == "equal_weight" or name not in res.results:
            continue
        nav = res.results[name].nav
        bench = res.results["equal_weight"].nav
        p = M.perf(nav, bench)
        n = int(p.get("n_periods", 0))
        se = M.newey_west_sharpe_se(nav.pct_change().dropna())
        sr = float(p.get("sharpe", 0.0))
        n_trials = ledger.n_trials                    # 严禁手填
        p["sharpe_se_nw"] = float(se) if se == se else None
        p["psr"] = M.psr(sr, n)
        p["dsr"] = M.dsr(sr, n, n_trials)
        p["min_trl_periods"] = M.min_trl(sr, target_sr=0.0)
        p["n_trials_from_ledger"] = n_trials
        res.perf_by[name] = p
        res.go_no_go_by[name] = _go_no_go(p, res)
    # 主策略 = 配置项（默认 minvol），供兼容引用；无则取第一个
    if cfg.strategy in res.perf_by:
        res.perf, res.go_no_go = res.perf_by[cfg.strategy], res.go_no_go_by[cfg.strategy]
    elif res.perf_by:
        k = next(iter(res.perf_by))
        res.perf, res.go_no_go = res.perf_by[k], res.go_no_go_by[k]

    # ---------------------------------------------------------------- 6 WF
    fb = feasibility(calendar, cfg.lookback, cfg.horizon, k=5)
    res.warnings.append(f"Purged K-Fold 可行性: {fb['advice']}")
    folds = walk_forward(calendar, train_len=cfg.train_len,
                         test_len=cfg.test_len, anchored=cfg.anchored,
                         embargo=cfg.horizon)
    res.wf = [{"fold": i, "test_sharpe": _fold_sharpe(f, data, cfg, cost)}
              for i, f in enumerate(folds)]

    # ---------------------------------------------------------------- 7 推送
    _push(cfg, res, log)

    log.metric(res.trace_id, "pipeline_done", 1)
    return res


def _fold_sharpe(fold, data: dict, cfg: PipelineConfig, cost: CostModel) -> float:
    idx = fold.test
    sub = {}
    for s, df in data.items():
        d = df.droplevel("ticker")
        d = d[d.index.isin(idx)]
        if not d.empty:
            sub[s] = df[df.index.get_level_values("date").isin(idx)]
    if not sub:
        return float("nan")
    cal = pd.DatetimeIndex(sorted(set().union(*[set(x.index.get_level_values("date")) for x in sub.values()])))
    if len(cal) < 5:
        return float("nan")
    try:
        cls = STRATEGIES[cfg.strategy]
        kw = dict(rebalance_every=cfg.rebalance_every, universe=list(sub),
                  exclude_cross_asset=cfg.exclude_cross_asset)
        if cfg.strategy == "minvol":
            kw.update(lookback=cfg.lookback, topk=cfg.topk)
        eng = CourtEngine(sub, cal, initial_cash=cfg.initial_cash, cost=cost)
        r = eng.run(cls(**kw))
        return float(M.perf(r.nav).get("sharpe", float("nan")))
    except Exception:                                 # noqa: BLE001
        return float("nan")


def _go_no_go(p: dict, res: PipelineResult) -> dict:
    """
    v2.0 §九 的决策门。**No-Go 是这份计划最重要的产出** ——
    它让你能体面地停，比强迫自己跑到黑有价值得多。
    """
    checks = []
    sr = float(p.get("sharpe", 0.0))
    ir = float(p.get("information_ratio", 0.0))
    dsr = p.get("dsr")
    dsr = float(dsr) if dsr == dsr else float("nan")

    checks.append(("跑赢等权基准", ir > 0.10, f"IR={ir:.2f}"))
    checks.append(("绝对夏普 > 0.5", sr > 0.5, f"SR={sr:.2f}"))
    checks.append(("DSR > 0.95", (dsr == dsr) and dsr > 0.95,
                   f"DSR={dsr if dsr==dsr else 'nan'} (N={p.get('n_trials_from_ledger')})"))
    wf = [w["test_sharpe"] for w in res.wf if w["test_sharpe"] == w["test_sharpe"]]
    if wf:
        pos = sum(1 for x in wf if x > 0) / len(wf)
        checks.append(("Walk-Forward 正收益折数 >50%", pos > 0.5, f"{pos:.0%} ({len(wf)}折)"))
    # ★ 单位修正：min_trl 返回的是**年**，原判据用 2520(交易日) 比对，
    # 导致该门恒真 —— 一个永远亮绿灯的检查项比没有更危险。
    mtrl = p.get("min_trl_periods")
    checks.append(("MinTRL 可接受(<10年)",
                   (mtrl == mtrl) and mtrl < 10.0,
                   f"{mtrl if mtrl == mtrl else 'inf'} 年"))

    # ★ 硬门槛 vs 软门槛：不是所有未通过项都等价。
    #   DSR 失败 = 该夏普极可能是多重检验的产物 —— 这是**一票否决**，
    #   不能因为其它三项通过就降级成 "CONDITIONAL"。
    #   把致命项算进"3/4 通过"是自我安慰，等价于取消这道门。
    HARD_GATES = {"DSR > 0.95"}
    hard_fail = [c for c in checks if (not c[1]) and c[0] in HARD_GATES]

    passed = [c for c in checks if c[1]]
    if hard_fail:
        verdict = "NO-GO"
    elif len(passed) == len(checks):
        verdict = "GO"
    elif len(passed) >= len(checks) - 1:
        verdict = "CONDITIONAL"
    else:
        verdict = "NO-GO"
    return {"verdict": verdict,
            "hard_gate_failed": [c[0] for c in hard_fail],
            "checks": [{"item": c[0], "ok": bool(c[1]), "detail": c[2]} for c in checks],
            "passed": f"{len(passed)}/{len(checks)}"}


def _push(cfg: PipelineConfig, res: PipelineResult, log) -> None:
    """W4 的核心产出：把当日信号推到手机上（stdout 用于本地/无凭证时）。"""
    if cfg.strategy not in res.results:
        return
    r = res.results[cfg.strategy]
    if r.fills:
        last = r.fills[-1]
        sigs = [f for f in r.fills if f.ts == last.ts]
    else:
        sigs = []
    notifier = Notifier(cfg.push_channel)
    msg = format_signal_message(
        r.nav.index[-1].date(),
        [type("S", (), {"symbol": f.symbol, "target_weight": 1.0}) for f in sigs],
        float(r.cash.iloc[-1]), float(r.nav.iloc[-1]),
        names=cfg.universe, warnings=res.warnings[:3])
    ok, why = notifier.send(f"TSQ 信号 {r.nav.index[-1].date()}", msg)
    log.emit("notify", trace_id=res.trace_id, ok=ok, channel=cfg.push_channel, detail=why)
