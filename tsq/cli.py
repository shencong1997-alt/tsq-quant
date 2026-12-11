# -*- coding: utf-8 -*-
"""
CLI 入口。

  python -m tsq.cli probe            # 探测所有 provider 是否存活
  python -m tsq.cli fetch --all      # 抓取整个 universe
  python -m tsq.cli dq               # 生成 DQ 日报
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd

from .fabric import DataFabric
from .providers import PROVIDERS, SOURCES_HTTP, SOURCES_PIP
from .universe import UNIVERSE

ROOT = os.environ.get("TSQ_DATA", os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data"))


def cmd_probe(args):
    """探测每个 provider 的存活状态 —— 换电脑/换网络后第一步先跑它。"""
    fabric = DataFabric(ROOT, chain=args.chain.split(",") if args.chain else None)
    probe_sym = args.symbol
    print(f"{'source':<12} {'kind':<6} {'status':<8} {'bars':>6} {'ms':>8}  note")
    print("-" * 60)
    for name in ([*SOURCES_HTTP, *SOURCES_PIP] if not args.chain else [args.chain]):
        fn = PROVIDERS[name]
        kind = "HTTP" if name in SOURCES_HTTP else "pip"
        t0 = time.perf_counter()
        try:
            df = fn(probe_sym, 60)
            ms = (time.perf_counter() - t0) * 1000
            ok = df is not None and not df.empty
            print(f"{name:<12} {kind:<6} {'OK' if ok else 'EMPTY':<8} "
                  f"{(len(df) if df is not None else 0):>6} {ms:>8.0f}")
        except Exception as e:                       # noqa: BLE001
            ms = (time.perf_counter() - t0) * 1000
            print(f"{name:<12} {kind:<6} {'FAIL':<8} {'-':>6} {ms:>8.0f}  "
                  f"{type(e).__name__}: {str(e)[:40]}")
    print("\n健康账:")
    for k, v in fabric.health.items():
        print(f"  {k:<12} ok={v['ok']:<4} fail={v['fail']:<4} "
              f"consec_fail={v['consec_fail']:<3} ema={v['ema_ms']}ms")


def cmd_fetch(args):
    fabric = DataFabric(ROOT, chain=args.chain.split(",") if args.chain else None)
    uni = UNIVERSE if args.all else {args.symbol: UNIVERSE.get(args.symbol, args.symbol)}
    frames, reports = fabric.fetch_universe(uni, days=args.days, sleep=args.sleep)
    print(f"{'symbol':<12} {'name':<16} {'src':<11} {'bars':>6} {'xcheck':<18} {'':<2}")
    print("-" * 76)
    for r in reports:
        name = r.get("name", "")
        print(f"{r.get('symbol',''):<12} {name:<14} {str(r.get('source')):<11} "
              f"{r.get('bars',0):>6} {str(r.get('cross_check')):<18}")
        for w in r.get("warnings") or []:
            print(f"    ! {w}")
    ok = sum(1 for r in reports if r.get("bars"))
    print(f"\n{ok}/{len(reports)} 成功")


def cmd_dq(args):
    fabric = DataFabric(ROOT)
    frames = {}
    for sym in UNIVERSE:
        p = os.path.join(fabric.raw_dir, f"{sym}.parquet")
        if os.path.exists(p):
            frames[sym] = pd.read_parquet(p)
    if not frames:
        print("无本地数据, 先跑 fetch")
        return
    df = fabric.dq_report(frames)
    print(df.to_string(index=False))
    bad = df[df["verdict"] != "PASS"]
    print(f"\n{len(df) - len(bad)}/{len(df)} PASS")
    if len(bad):
        sys.exit(1)          # DQ 不过就非零退出, 让 CI / 定时任务能拦住


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tsq", description="TSQ free data fabric")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe", help="探测所有数据源存活")
    p.add_argument("--symbol", default="sh510300")
    p.add_argument("--chain", default="")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("fetch", help="抓取数据")
    p.add_argument("--all", action="store_true")
    p.add_argument("--symbol", default="sh510300")
    p.add_argument("--days", type=int, default=800)
    p.add_argument("--sleep", type=float, default=0.25)
    p.add_argument("--chain", default="")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("dq", help="生成 DQ 日报")
    p.set_defaults(func=cmd_dq)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
