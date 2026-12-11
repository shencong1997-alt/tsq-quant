# -*- coding: utf-8 -*-
"""
TSQ data fabric —— 主编排层: 降级链 + 健康账 + 交叉校验 + 持久化 + 新鲜度门。

它要防的四件事, 按危险程度倒序:

  1. 静默降级   —— 接口返回 200 但内容少了/停了/错灌了。比断供危险十倍, 熔断电路抓不到。
  2. 数据过期   —— 缓存没更新, 用三天前的数据算今天的信号, 实盘直接错单。
  3. 单源脏值   —— AKShare 已知 600734 出现过 open=-0.13, 靠双源交叉校验和 canon 双拦。
  4. 真·断供   —— 所有源都挂。这一条反而最好处理: 明确失败, 有冷备可读。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from typing import Iterable

import pandas as pd

from .core import (DataStaleError, ProviderExhausted,
                   canon_frame, check_freshness)
from .providers import PROVIDERS, SOURCES_HTTP, SOURCES_PIP, CROSS_CHECK_PAIR

__all__ = ["DataFabric", "FetchReport"]

_HEALTH_FILE = "health.json"
_MANIFEST_FILE = "manifest.json"


class FetchReport(dict):
    """一次抓取的结构化结果, 直接可 JSON 序列化进日志。"""

    def pretty(self) -> str:
        rows = [
            f"symbol         : {self.get('symbol')}",
            f"primary_source : {self.get('source')}",
            f"bars           : {self.get('bars')}",
            f"canon_dropped  : {self.get('dropped')}",
            f"cross_check    : {self.get('cross_check')}",
            f"data_hash      : {self.get('hash')}",
            f"elapsed_ms     : {self.get('elapsed_ms')}",
        ]
        if self.get("warnings"):
            rows.append("warnings       :")
            rows += [f"  - {w}" for w in self["warnings"]]
        return "\n".join(rows)


class DataFabric:
    """
    root/
      raw/       <sym>.parquet      不可变 canon 帧 ( audits 用 )
      health.json                     provider 健康账 (持续化)
      manifest.json                   每次落盘的 hash / 行数 / 时间戳
    """

    def __init__(self, root: str, chain: Iterable[str] | None = None):
        self.root = os.path.abspath(root)
        self.raw_dir = os.path.join(self.root, "raw")
        os.makedirs(self.raw_dir, exist_ok=True)
        self.chain = list(chain) if chain else [*SOURCES_HTTP, *SOURCES_PIP]
        self._health_path = os.path.join(self.root, _HEALTH_FILE)
        self._manifest_path = os.path.join(self.root, _MANIFEST_FILE)
        self.health = self._load_json(self._health_path, default={})
        self.manifest = self._load_json(self._manifest_path, default={})

    # ---------------- IO helpers ----------------
    @staticmethod
    def _load_json(path: str, default):
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return dict(default)
        return dict(default)

    def _save_json(self, path: str, obj) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp, path)          # 原子替换, 防止写一半崩溃

    # ---------------- health ledger ----------------
    def _note(self, source: str, ok: bool, latency_ms: float, note: str = "") -> None:
        h = self.health.setdefault(source, {
            "ok": 0, "fail": 0, "consec_fail": 0,
            "last_ok": None, "last_fail": None,
            "ema_ms": 0.0, "last_note": "",
        })
        if ok:
            h["ok"] += 1
            h["consec_fail"] = 0
            h["last_ok"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            # EMA 平滑延迟, 用于把慢源自动排到后面
            h["ema_ms"] = round(0.8 * h["ema_ms"] + 0.2 * latency_ms, 1) if h["ema_ms"] else round(latency_ms, 1)
        else:
            h["fail"] += 1
            h["consec_fail"] += 1
            h["last_fail"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            h["last_note"] = note
        self._save_json(self._health_path, self.health)

    def _ordered_chain(self) -> list[str]:
        """
        按健康度重排: 连续失败过多的源降级到末尾, 慢的往后放。
        这一层让「多源冗余」不再是一句纸面承诺 —— 坏源会被自动降权。
        """
        def _k(s: str):
            h = self.health.get(s, {})
            return (1 if h.get("consec_fail", 0) >= 3 else 0,
                    h.get("ema_ms", 0.0))
        return sorted(self.chain, key=_k)

    # ---------------- core ----------------
    def fetch(
        self,
        symbol: str,
        days: int = 800,
        strict: bool = True,
        cross_check: bool = True,
        max_lag_days: int = 3,
        persist: bool = True,
        market_last_bar: pd.Timestamp | None = None,
    ) -> tuple[pd.DataFrame, FetchReport]:
        """
        单标的抓取。返回 (canon 帧, 报告)。抛 ProviderExhausted 表示全部失败。
        """
        t0 = time.perf_counter()
        warnings: list[str] = []

        raw, used_source = None, None
        for src in self._ordered_chain():
            fn = PROVIDERS.get(src)
            if fn is None:
                continue
            ts = time.perf_counter()
            try:
                df = fn(symbol, days)
            except Exception as e:                    # noqa: BLE001
                self._note(src, False, 0.0, f"{type(e).__name__}: {e}")
                warnings.append(f"{src} 失败 {type(e).__name__}: {e}")
                continue
            ms = (time.perf_counter() - ts) * 1000
            if df is None or df.empty or len(df) < 2:
                self._note(src, False, ms, "空结果")
                warnings.append(f"{src} 返回空")
                continue
            self._note(src, True, ms)
            raw, used_source = df, src
            break

        if raw is None:
            rep = FetchReport(symbol=symbol, source=None, bars=0,
                              error="all providers failed", warnings=warnings)
            raise ProviderExhausted(json.dumps(rep, ensure_ascii=False, default=str))

        n_raw = len(raw)
        canon = canon_frame(raw, symbol, strict=strict)
        dropped = n_raw - len(canon)
        if dropped:
            warnings.append(f"canon 剔除 {dropped}/{n_raw} 行畸形数据")

        # --- 交叉校验: 异族独立源比对, 专治静默脏值 ---
        ck = "skipped"
        if cross_check and len(canon) > 0:
            ck = self._cross_check(symbol, canon, warnings, exclude=used_source)

        # --- 新鲜度门 (交易日口径, 感知全市场休市) ---
        if not canon.empty:
            try:
                check_freshness(canon, symbol, max_lag_days=max_lag_days,
                                market_last_bar=market_last_bar)
            except DataStaleError as e:
                warnings.append(str(e))

        digest = ""
        if persist and not canon.empty:
            digest = self._persist(symbol, canon, used_source, dropped)

        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        rep = FetchReport(symbol=symbol, source=used_source, bars=len(canon),
                          dropped=dropped, cross_check=ck, hash=digest,
                          elapsed_ms=elapsed, warnings=warnings)
        return canon, rep

    # ---------------- cross-check ----------------
    def _cross_check(self, symbol: str, canon: pd.DataFrame, warnings: list[str],
                     exclude: str | None = None) -> str:
        """
        拿第二个**与主源不同的**独立源做同日收盘价比对。

        为什么必须排除主源: 主源降级到 tencent 之后, 若交叉校验又挑中 tencent,
        就是拿自己跟自己比 —— 结果永远 PASS。而这条防线的全部意义恰在于「独立第三方」。
        这是个会长期伪装成正常工作的 bug。

        差异 >0.5% 的行数占比 >2% => 疑似脏值并告警。
        这里只告警、不静默修正 —— 修正应由人确认后走 quarantine 流程。
        """
        for alt in CROSS_CHECK_PAIR:
            if alt == exclude:
                continue
            fn = PROVIDERS.get(alt)
            if fn is None:
                continue
            try:
                other = canon_frame(fn(symbol, 30), symbol, strict=False)
            except Exception:                          # noqa: BLE001
                continue
            if other.empty:
                continue
            a = canon["close"].tail(30).droplevel("ticker")
            b = other["close"].droplevel("ticker")
            joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
            if joined.empty:
                continue
            diff = (joined["a"] - joined["b"]).abs() / joined["b"].replace(0, pd.NA)
            bad = int((diff > 0.005).sum())
            ratio = bad / len(joined)
            if ratio > 0.02:
                warnings.append(
                    f"交叉校验告警: {alt} 与主源近 {len(joined)} 日收盘价 "
                    f"{bad} 行差异 >0.5% (占比 {ratio:.1%}), 疑似脏值请人工确认")
                return f"FAIL({alt}:{bad}/{len(joined)})"
            return f"PASS({alt}:{len(joined)})"
        return "no_available_alt"

    # ---------------- persist ----------------
    def _persist(self, symbol: str, df: pd.DataFrame, source: str | None, dropped: int) -> str:
        path = os.path.join(self.raw_dir, f"{symbol}.parquet")
        df.to_parquet(path, engine="pyarrow", compression="zstd")
        payload = df.reset_index().to_csv(index=False).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()[:16]
        self.manifest[symbol] = {
            "source": source, "rows": len(df), "dropped": dropped,
            "hash": digest, "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "last_bar": str(df.index.get_level_values("date").max().date()),
        }
        self._save_json(self._manifest_path, self.manifest)
        return digest

    # ---------------- bulk ----------------
    def fetch_universe(
        self,
        universe: dict[str, str],
        days: int = 800,
        sleep: float = 0.6,
        **kw,
    ) -> tuple[dict[str, pd.DataFrame], list[FetchReport]]:
        """
        批量抓取, 单标的失败不拖垮整体。

        新鲜度判定分两趟:
          趟 1  逐标的抓取, 暂不判 freshness (因为还不知道市场共识日期)
          趟 2  用全部标的的最后交易日取**众数**作为市场共识日期, 再逐个判
        这样国庆/春节休市会被正确识别为休市而非过期, 不会天天误报。
        """
        frames: dict[str, pd.DataFrame] = {}
        reports: list[FetchReport] = []
        for sym, name in universe.items():
            try:
                # 第一趟: max_lag_days 置为无穷 => 跳过 freshness, 先拿到数据
                df, rep = self.fetch(sym, days=days, max_lag_days=10**6, **kw)
                frames[sym] = df
                reports.append(FetchReport(rep, name=name))
            except ProviderExhausted as e:
                reports.append(FetchReport(symbol=sym, name=name,
                                           source=None, bars=0, error=str(e)))
            time.sleep(sleep)          # 礼貌节流, 别把免费源搞封了

        # ---- 趟 2: 市场共识 + freshness ----
        last_bars = [df.index.get_level_values("date").max()
                     for df in frames.values() if not df.empty]
        consensus = pd.Series(last_bars).mode().iloc[0] if last_bars else None
        if consensus is not None:
            for rep in reports:
                sym, df = rep.get("symbol"), frames.get(rep.get("symbol"))
                if df is None or df.empty:
                    continue
                try:
                    check_freshness(df, sym, market_last_bar=consensus,
                                    max_lag_days=kw.get("max_lag_days", 3))
                except DataStaleError as e:
                    rep.setdefault("warnings", []).append(str(e))
        return frames, reports

    # ---------------- report ----------------
    def dq_report(self, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        最小 DQ 日报 —— v2.0 §五 DQ 五项: freshness / rowcount / null / spike / dup。
        输出到一张表, 供每日过目; 有 FAIL 时判定为零容忍。

        两处刻意的设计:
          1. lag 用**交易日口径 + 市场共识**, 否则国庆/春节天天误报
          2. spike 阈值按 instrument 的涨跌幅上限分派, 否则科创/创业板 ETF 天天误报
        教训一致: 会误报的检测会被人习惯性忽略, 最终连真故障一起漏掉。
        """
        from .core import max_daily_move, trading_lag_days

        rows = []
        today = pd.Timestamp.today().normalize()

        last_bars = [df.index.get_level_values("date").max()
                     for df in frames.values() if not df.empty]
        consensus = pd.Series(last_bars).mode().iloc[0] if last_bars else None

        for sym, df in frames.items():
            if df.empty:
                rows.append({"symbol": sym, "rows": 0, "verdict": "FAIL(empty)"})
                continue
            dates = df.index.get_level_values("date")
            last = dates.max()
            # 与市场共识对齐 => 全市场休市, lag 记 0
            lag = 0 if (consensus is not None and last >= consensus) \
                else trading_lag_days(last, today)

            ret = df["close"].pct_change().abs().droplevel("ticker")
            thr = max_daily_move(sym)
            spike = int((ret > thr).sum())
            nulls = int(df[["open", "high", "low", "close"]].isna().any(axis=1).sum())
            dup = int(dates.duplicated().sum())

            fails = []
            if lag > 3:
                fails.append(f"stale({lag}td)")
            if spike:
                fails.append(f"spike({spike}>{thr:.1%})")
            if nulls:
                fails.append(f"null({nulls})")
            if dup:
                fails.append(f"dup({dup})")
            rows.append({
                "symbol": sym, "rows": len(df), "last_bar": str(last.date()),
                "lag_td": lag, "spike_thr": f"{thr:.1%}", "spike": spike,
                "null_ohlc": nulls, "dup_pk": dup,
                "verdict": "FAIL " + ",".join(fails) if fails else "PASS",
            })
        return pd.DataFrame(rows)
