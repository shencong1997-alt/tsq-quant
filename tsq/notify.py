# -*- coding: utf-8 -*-
"""
信号推送 —— v2.0 §六 W4，第一个"能截图发给人看"的成果。

全部走免费渠道，零成本：
    企业微信群机器人   20 条/分钟，免费，无需会员（推荐，额度最宽）
    PushPlus          200 条/天，免费
    Server酱          仅 5 条/天（免费版太紧，不推荐作主渠道）

日线策略一天 1~3 条，任何一个渠道的免费额度都绰绰有余。

设计取舍：不做失败重试轰炸。推送失败只记录，不阻塞主流程 ——
信号没推到可以用手动补看，但主流程挂掉会让当日信号全部丢失。
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

__all__ = ["Notifier", "format_signal_message"]


class Notifier:
    def __init__(self, channel: str = "wecom", key: str | None = None):
        """
        channel: wecom | pushplus | serverchan | stdout
        key    : wecom 用 webhook 完整 URL 的 key 段；pushplus/serverchan 用 token
        """
        self.channel = channel
        self.key = key or os.environ.get(
            {"wecom": "WECOM_WEBHOOK_KEY", "pushplus": "PUSHPLUS_TOKEN",
             "serverchan": "SERVERCHAN_KEY"}.get(channel, ""), "")

    def send(self, title: str, content: str = "") -> tuple[bool, str]:
        try:
            if self.channel == "wecom":
                return self._wecom(title, content)
            if self.channel == "pushplus":
                return self._pushplus(title, content)
            if self.channel == "serverchan":
                return self._serverchan(title, content)
            print(f"[stdout]{title}\n{content}")
            return True, "stdout"
        except Exception as e:                        # noqa: BLE001
            return False, f"{type(e).__name__}: {e}"

    # ---------------- 渠道 ----------------
    def _wecom(self, title: str, content: str) -> tuple[bool, str]:
        if not self.key:
            return False, "缺少 WECOM_WEBHOOK_KEY"
        url = f"https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key={self.key}"
        body = json.dumps({"msgtype": "markdown",
                           "markdown": {"content": f"**{title}**\n\n{content}"}},
                          ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            j = json.loads(r.read().decode("utf-8"))
        ok = j.get("errcode") == 0
        return ok, j.get("errmsg", "")

    def _pushplus(self, title: str, content: str) -> tuple[bool, str]:
        if not self.key:
            return False, "缺少 PUSHPLUS_TOKEN"
        body = json.dumps({"token": self.key, "title": title, "content": content,
                           "template": "markdown"}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            "https://www.pushplus.plus/send", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            j = json.loads(r.read().decode("utf-8"))
        return j.get("code") == 200, str(j.get("msg", ""))

    def _serverchan(self, title: str, content: str) -> tuple[bool, str]:
        if not self.key:
            return False, "缺少 SERVERCHAN_KEY"
        import urllib.parse
        data = urllib.parse.urlencode({"title": title[:32], "desp": content}).encode()
        req = urllib.request.Request(f"https://sctapi.ftqq.com/{self.key}.send", data=data)
        with urllib.request.urlopen(req, timeout=15) as r:
            j = json.loads(r.read().decode("utf-8"))
        return j.get("code") == 0, str(j.get("message", ""))


def format_signal_message(ts, signals, cash: float, equity: float,
                          names: dict[str, str] | None = None,
                          warnings: list[str] | None = None) -> str:
    """把 Signal 列表渲染成人能直接照着下单的短信。"""
    names = names or {}
    lines = [f"> 决策日 {ts}", "", "| 标的 | 目标权重 | 建议份额 |",
             "|---|---|---|"]
    for s in sorted(signals, key=lambda x: -x.target_weight):
        if abs(s.target_weight) < 1e-6:
            continue
        lines.append(f"| {s.symbol} {names.get(s.symbol, '')} "
                     f"| {s.target_weight:.1%} | 见下 |")
    lines += ["", f"现金 {cash:,.2f} · 权益 {equity:,.2f}", ""]
    lines.append("**下单纪律**：10:00 后下单，不在集合竞价、不在开盘 5 分钟内。")
    if warnings:
        lines += ["", "**告警**"] + [f"- {w}" for w in warnings]
    return "\n".join(lines)
