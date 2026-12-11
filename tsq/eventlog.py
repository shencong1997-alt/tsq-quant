# -*- coding: utf-8 -*-
"""
结构化事件日志 —— v2.0 §4.4，v1.0 完全是零。

v1.0 有一句"逐笔归因 intent_id → fill → venue_exec_id 全链路 trace"，
但全文没有一行日志设计 —— 所以那句话是不可能实现的，
连带导致 M7「回测 vs 实盘偏差」的验收门在技术上无法测量。

这里只需要 ~80 行，但要在一开始就有。它是所有事后分析的地基。

关键约定：
  - 一行一个 JSON 对象（JSONL），可 tail、可 grep、可流式消费
  - 每个 order/fill 都带 trace_id，把同一次决策的所有事件串起来
  - assumption_trace 不只记"为什么是这个价"，必须记**决策时刻的完整状态**
    (cash/position/universe)，否则事后无法复现
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone

__all__ = ["EventLog", "get_log", "new_trace_id"]


def new_trace_id(prefix: str = "run") -> str:
    return f"{prefix}-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"


class EventLog:
    """线程安全的 JSONL 事件日志。"""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._fh = None

    # ---------------- 写入 ----------------
    def emit(self, event: str, **payload) -> dict:
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event": event,
            **payload,
        }
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        return rec

    def signal(self, trace_id: str, ts, symbol: str, target_weight: float,
               cash: float, pos: dict, meta: dict | None = None) -> dict:
        return self.emit("signal", trace_id=trace_id, ts=str(ts), symbol=symbol,
                         target_weight=target_weight,
                         state_before={"cash": cash, "position": pos},
                         **(meta or {}))

    def order(self, trace_id: str, order) -> dict:
        return self.emit("order", trace_id=trace_id, cl_ord_id=order.cl_ord_id,
                         ts=str(order.ts), symbol=order.symbol, side=order.side,
                         qty=order.qty, state=order.state, reason=order.reason)

    def fill(self, trace_id: str, f) -> dict:
        return self.emit("fill", trace_id=trace_id, cl_ord_id=f.cl_ord_id,
                         ts=str(f.ts), symbol=f.symbol, side=f.side, qty=f.qty,
                         price=f.price, fee=f.fee,
                         assumption_trace=f.assumption_trace)

    def metric(self, trace_id: str, name: str, value, **kw) -> dict:
        return self.emit("metric", trace_id=trace_id, name=name, value=value, **kw)

    def warning(self, trace_id: str, msg: str) -> dict:
        return self.emit("warning", trace_id=trace_id, message=msg)

    # ---------------- 读取 ----------------
    def read(self, event: str | None = None) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event is None or rec.get("event") == event:
                    out.append(rec)
        return out

    def frame(self, event: str | None = None):
        import pandas as pd
        return pd.DataFrame(self.read(event))


_DEFAULT: EventLog | None = None


def get_log(path: str | None = None) -> EventLog:
    global _DEFAULT
    if _DEFAULT is None:
        root = path or os.environ.get("TSQ_DATA", "./data")
        _DEFAULT = EventLog(os.path.join(root, "events.jsonl"))
    return _DEFAULT
