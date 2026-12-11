#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TSQ 主运行器 —— 一次跑完 v2.0 的 W1~W16，输出一份 Markdown 决策报告。

    python run_report.py                 # 用本地已有数据
    python run_report.py --refetch       # 重新拉免费源
    python run_report.py --push wecom    # 顺便推送信号到企业微信

产出：outputs/report-<ts>.md  +  data/research_ledger.json  +  data/events.jsonl
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

from tsq.factor_qc import ic_noise_floor  # noqa: E402
from tsq.pipeline import PipelineConfig, run  # noqa: E402

OUT = "./outputs"


def _fmt_pct(x, d=2):
    return "—" if x is None or x != x else f"{x * 100:.{d}f}%"


def _fmt(x, d=2):
    return "—" if x is None or x != x else f"{x:.{d}f}"


def build_report(res, cfg) -> str:
    L = []
    L.append(f"# TSQ 决策报告 · {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    L.append(f"> trace_id `{res.trace_id}` ｜ 策略 `{cfg.strategy}` ｜ "
             f"初始资金 ¥{cfg.initial_cash:,.0f} ｜ 数据源：免费（腾讯/新浪）\n")

    # ---------------- 1 数据质量 ----------------
    L.append("## 一、数据质量\n")
    if res.dq is not None and not res.dq.empty:
        n_pass = int((res.dq["verdict"] == "PASS").sum())
        L.append(f"DQ 日报：**{n_pass}/{len(res.dq)} PASS**\n")
        L.append(res.dq.to_markdown(index=False))
    L.append("\n")

    # ---------------- 2 因子 ----------------
    L.append("\n## 二、因子准入卡\n")
    if res.factor_table is not None and not res.factor_table.empty:
        L.append(res.factor_table.to_markdown(index=False))
        n_admit = len(res.factor_scores)
        L.append(f"\n\n**准入通过 {n_admit} / {len(res.factor_table)}**")
        L.append(f" ｜ 有效独立维度 **{res.effective_bets:.2f}**"
                 f"（共 {len(res.factor_table)} 个因子）\n")

        n_cross = res.panel.index.get_level_values("ticker").nunique() if res.panel is not None else 0
        nf = ic_noise_floor(n_cross)
        L.append("\n### 为什么这些因子过不了卡 —— 噪声地板\n")
        L.append(f"横截面宽度 **{n_cross}** 个标的。两个随机排列的 Spearman 相关方差为 1/(n-1)，"
                 f"故纯噪声的 IC 标准差 = **{nf['ic_std_noise_floor']}**。\n\n")
        L.append("| |IC| 水平 | ICIR 理论上限 | 准入阈值 0.30 是否可达 |\n|---|---|---|---|\n")
        for ic in (0.02, 0.05, 0.10):
            v = nf[f"icir_ceiling_at_ic_{ic:.2f}"]
            L.append(f"| {ic:.2f} | {v:.3f} | {'✅' if v >= 0.30 else '❌ 不可达'} |\n")
        L.append(f"\n达到 ICIR≥0.30（|IC|=0.05）至少需要 **{nf['min_cross_for_icir_0.30_at_ic_0.05']}** "
                 f"个标的的横截面。\n\n> **这不是阈值定得太严，而是横截面太窄。** "
                 f"正确处置是拓宽标的池（≥40 只），不是下调阈值 —— 下调阈值等于取消质检。\n")
    L.append("\n")

    # ---------------- 3 回测 ----------------
    L.append("\n## 三、回测对比（Court Engine）\n")
    L.append("| 策略 | 期末净值 | 成交笔数 | 拒单 | 守恒律违规 |\n|---|---|---|---|---|\n")
    for name, r in res.results.items():
        L.append(f"| {name} | {r.nav.iloc[-1]:,.2f} | {len(r.fills)} | "
                 f"{len(r.rejected)} | {len([v for v in r.violations if '守恒' in v])} |\n")
    L.append("\n")

    # ---------------- 4 绩效 ----------------
    if res.perf_by:
        L.append("\n## 四、绩效与防过拟合（按策略）\n")
        L.append("| 策略 | 年化 | 波动 | 夏普 | 索提诺 | 最大回撤 | IR | PSR | **DSR** | MinTRL(年) |\n")
        L.append("|---|---|---|---|---|---|---|---|---|---|\n")
        for sname, p in res.perf_by.items():
            L.append(
                f"| {sname} | {_fmt_pct(p.get('ann_return'))} | {_fmt_pct(p.get('ann_vol'))} "
                f"| {_fmt(p.get('sharpe'))} | {_fmt(p.get('sortino'))} "
                f"| {_fmt_pct(p.get('max_drawdown'))} | {_fmt(p.get('information_ratio'))} "
                f"| {_fmt(p.get('psr'), 4)} | **{_fmt(p.get('dsr'), 4)}** "
                f"(N={p.get('n_trials_from_ledger')}) | {_fmt(p.get('min_trl_periods'), 1)} |\n")
        L.append("\n> 口径：periods=252 ｜ rf=1.5% 年化 ｜ 胜率为周期口径 ｜ VaR 参数法。\n"
                 "> DSR 的 N 来自 research_ledger（累计试验次数），非手填 —— 防止「调参调到 DSR 好看」。\n")

    # ---------------- 5 Walk-Forward ----------------
    if res.wf:
        L.append("\n## 五、Walk-Forward\n")
        L.append("| 折 | 测试段夏普 |\n|---|---|\n")
        for w in res.wf:
            L.append(f"| {w['fold']} | {_fmt(w['test_sharpe'])} |\n")
        vals = [w["test_sharpe"] for w in res.wf if w["test_sharpe"] == w["test_sharpe"]]
        if vals:
            L.append(f"\n正收益折数 **{sum(1 for v in vals if v > 0)}/{len(vals)}**，"
                     f"均值 {_fmt(sum(vals) / len(vals))}，标准差 {_fmt(pd.Series(vals).std())}。\n")

    # ---------------- 6 Go / No-Go ----------------
    if res.go_no_go_by:
        L.append("\n## 六、Go / No-Go 决策门\n")
        for sname, g in res.go_no_go_by.items():
            L.append(f"### 策略 `{sname}`：判定 **{g['verdict']}**（{g['passed']}）\n")
            L.append("| 检查项 | 结果 | 明细 |\n|---|---|---|\n")
            for c in g["checks"]:
                L.append(f"| {c['item']} | {'✅' if c['ok'] else '❌'} | {c['detail']} |\n")
            L.append("\n")
        L.append("> No-Go 是这份计划最重要的产出。它让你能**体面地停**，"
                 "比强迫自己跑到黑有价值得多。\n")

    # ---------------- 7 告警 ----------------
    if res.warnings:
        L.append("\n## 七、告警\n")
        seen = set()
        for w in res.warnings:
            if w in seen:
                continue
            seen.add(w)
            L.append(f"- {w}\n")

    L.append("\n---\n")
    L.append("*本报告由 Court Engine 单引擎产出。*"
             "*回测不代表未来收益；是否执行由你本人决定并自担风险。*\n")
    return "".join(L)


def main():
    ap = argparse.ArgumentParser(description="TSQ 主运行器")
    ap.add_argument("--refetch", action="store_true", help="重新从免费源拉数据")
    ap.add_argument("--strategy", default="minvol")
    # 扩池后含 ¥100+ 的债券/REIT ETF, ¥10,000 不足以买 1 手(最小 100 份),
    # 会导致 MinVol 全程零成交。演示资金上调至 ¥100,000; quant-10k 用户应剔除高价标的。
    ap.add_argument("--cash", type=float, default=100_000.0)
    # MinVol 作为「跨资产低波动配置」应为分散化篮子, 而非单一重仓; top-3 更稳健。
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--lookback", type=int, default=60)
    ap.add_argument("--exclude-cross-asset", action="store_true",
                    help="剔除黄金/纳指等跨资产标的（R1 存在性检验用）")
    ap.add_argument("--push", default="stdout", choices=["stdout", "wecom", "pushplus"])
    ap.add_argument("--root", default="./data")
    args = ap.parse_args()

    cfg = PipelineConfig(root=args.root, refetch=args.refetch, strategy=args.strategy,
                         initial_cash=args.cash, topk=args.topk,
                         lookback=args.lookback,
                         exclude_cross_asset=args.exclude_cross_asset,
                         push_channel=args.push)
    t0 = time.time()
    res = run(cfg)
    print(f"[pipeline] {time.time() - t0:.1f}s")

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"report-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_report(res, cfg))
    print(f"[report] {path}")

    if res.go_no_go:
        print(f"[verdict] {res.go_no_go['verdict']} ({res.go_no_go['passed']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
