# -*- coding: utf-8 -*-
"""
Research Ledger —— 研究自由度记账本。

DSR 的核心输入是"你一共试过多少次"。没有这个记账本，N 只能手填：
    填 1  => 自欺欺人
    填真实值 => 很多策略会立刻不合格，而后者才是真相

所以每次因子/参数试验都必须**自动**追加一行，DSR 的 N 从 ledger 读取。
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone

__all__ = ["ResearchLedger", "get_ledger"]


class ResearchLedger:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._lock = threading.Lock()

    def _read(self) -> dict:
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return {"trials": []}
        return {"trials": []}

    def _write(self, obj: dict) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp, self.path)

    def record(self, kind: str, name: str, params: dict | None = None,
               window: tuple | None = None, sharpe: float | None = None,
               note: str = "") -> int:
        """记录一次试验，返回累计试验序号（1-based）。"""
        with self._lock:
            obj = self._read()
            obj["trials"].append({
                "seq": len(obj["trials"]) + 1,
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "kind": kind, "name": name,
                "params": params or {},
                "window": [str(w) for w in window] if window else None,
                "sharpe": sharpe, "note": note,
            })
            self._write(obj)
            return len(obj["trials"])

    @property
    def n_trials(self) -> int:
        """DSR 的 N。**禁止手填**。"""
        return len(self._read().get("trials", []))

    def trials(self) -> list[dict]:
        return self._read().get("trials", [])

    def as_frame(self):
        import pandas as pd
        t = self.trials()
        return pd.DataFrame(t) if t else pd.DataFrame()

    def reset(self) -> None:
        self._write({"trials": []})


_DEFAULT: ResearchLedger | None = None


def get_ledger(path: str | None = None) -> ResearchLedger:
    global _DEFAULT
    if _DEFAULT is None:
        root = path or os.environ.get("TSQ_DATA", "./data")
        _DEFAULT = ResearchLedger(os.path.join(root, "research_ledger.json"))
    return _DEFAULT
