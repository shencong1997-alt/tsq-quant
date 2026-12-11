# -*- coding: utf-8 -*-
"""
TSQ providers —— 全部免费数据源, 无 API key, 无需付费。

设计原则 (这条比代码本身重要):

    ┌─ L1/L2/L3 走 urllib 直连 HTTP ── 零 pip 依赖 ─┐
    │  即使 pandas / akshare 全崩了也能拉到数据     │
    └──────────────────────────────────────────────┘
    ┌─ L4/L5 走 pip 库 ── 用作功能补充与第三方交叉校验 ─┐

每个 provider 只做一件事: 给定 symbol + 天数, 返回裸 DataFrame(date, open, high,
low, close, volume, amount, turnover)。归一化交给 core.canon_frame, provider 不碰。

关于复权口径 —— 这是本文件的关卡所在:
    前复权(qfq) 的因子会随**未来分红**回溯性改变 => 隐性未来函数, 禁止入仓。
    后复权(hfq) 的因子是 PIT-safe 的 => 入库。
所以 adj_factor 一律用 hfq_close / raw_close 现算, 从不直接取数据源的 qfq 结果。
"""
from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

import pandas as pd

__all__ = [
    "PROVIDERS", "SOURCES_HTTP", "SOURCES_PIP", "PROVIDER_VOLUME_UNIT",
    "normalize_volume",
    "em_daily", "tx_daily", "sina_daily", "ak_daily", "bs_daily",
    "to_secid", "http_json", "http_text",
]

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


# --------------------------------------------------------------------------
# HTTP 工具 (零依赖)
# --------------------------------------------------------------------------
def _opener(direct: bool):
    """
    direct=True  -> 强制绕过系统代理
    direct=False -> 跟随环境变量 (HTTPS_PROXY 等)

    为什么需要两套: 受限网络环境(公司内网/沙箱/某些家庭路由)里, 一部分金融
    域名的代理出口会被拒, 而直连可能是通的, 反之亦然。只赌一种模式,
    就等于把"换个网络环境"变成一个随机失败。
    """
    if direct:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _looks_blocked(text: str) -> bool:
    """识别上游「200 + 错误体」的限流/封禁形态 —— 免费源/代理常这么干。"""
    s = text.strip()
    if not s:
        return True
    low = s[:300].lower()
    for kw in ("rate limit", "too many", "请求过于频繁", "访问过于频繁",
               "busy", "blocked", "forbidden", "\"error\"", "展现体验", "访问被拒绝"):
        if kw in low:
            return True
    return False


def http_text(url: str, referer: str = "", timeout: int = 20,
              retries: int = 3, probe_both: bool = True) -> str:
    """
    按系统代理 -> 直连 的顺序各试一轮, 两种模式都失败才抛异常。

    这一层是"替补方案"思想在网络层的落地: 单一出口假设一旦不成立就随机失败,
    双模式探测把它变成确定性行为。

    抗限流增强：
      - retries 默认 3，且对每次失败做**指数退避 + 抖动**（0.5·2^i，封顶 8s），
        给免费源/代理喘息。429 等 HTTP 错误会被 urllib 抛成异常从而触发重试。
      - 识别上游「200 + 错误体」的限流形态（见 _looks_blocked），当作失败重试，
        避免把空壳 JSON 当真数据吞下去。
    """
    last: Exception | None = None
    modes = [False, True] if probe_both else [False]
    for direct in modes:
        for i in range(retries + 1):
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": UA, "Referer": referer, "Accept": "*/*"})
                with _opener(direct).open(req, timeout=timeout) as r:
                    raw = r.read()
                if not raw:
                    raise ValueError("empty response body")
                text = ""
                for enc in ("utf-8", "gbk"):
                    try:
                        text = raw.decode(enc)
                        break
                    except UnicodeDecodeError:
                        continue
                else:
                    text = raw.decode("utf-8", "replace")
                if _looks_blocked(text):
                    raise RuntimeError("upstream returned blocked/empty payload")
                return text
            except Exception as e:                # noqa: BLE001
                last = e
                if i < retries:
                    time.sleep(min(0.5 * (2 ** i) + random.random(), 8.0))
    raise last  # type: ignore[misc]


def http_json(url: str, **kw) -> dict:
    return json.loads(http_text(url, **kw))


# --------------------------------------------------------------------------
# 代码 -> 东财 secid
# --------------------------------------------------------------------------
def to_secid(symbol: str) -> str:
    """sh510300 -> 1.510300 ; sz159915 -> 0.159915"""
    s = symbol.strip().lower()
    m = re.match(r"^(sh|sz|bj)?(\d{6})$", s)
    if not m:
        raise ValueError(f"无法识别的代码: {symbol!r}")
    prefix, code = m.groups()
    if prefix is None:                       # 无前缀时按号段判
        if code[0] == "6" or code[:2] in {"51", "58", "56", "50", "11"}:
            prefix = "sh"
        else:
            prefix = "sz"
    return ("1." if prefix == "sh" else "0.") + code


# --------------------------------------------------------------------------
# L1  东方财富 push2his  —— 主源。字段最全, 含 amount / 换手率 / 涨跌幅
# --------------------------------------------------------------------------
_EM_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
_EM_UT = "fa5fd1943c7b386f172d6893dbfba10b"
# f51..f61 = 日期,开,收,高,低,量,额,振幅,涨跌幅,涨跌额,换手率
_EM_FIELDS2 = "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"


def _em_fetch(symbol: str, days: int, fqt: int, timeout: int = 20) -> pd.DataFrame:
    qs = urllib.parse.urlencode({
        "secid": to_secid(symbol), "ut": _EM_UT,
        "fields1": "f1,f2,f3,f4,f5,f6", "fields2": _EM_FIELDS2,
        "klt": "101", "fqt": str(fqt),
        "beg": "0", "end": "20500101", "lmt": str(int(days)),
    })
    j = http_json(f"{_EM_URL}?{qs}", referer="https://quote.eastmoney.com/",
                  timeout=timeout, retries=1)
    node = (j or {}).get("data") or {}
    klines = node.get("klines") or []
    if not klines:
        return pd.DataFrame()
    rows = [ln.split(",") for ln in klines]
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low",
                                     "volume", "amount", "amplitude",
                                     "pct_chg", "chg", "turnover"][: len(rows[0])])
    return df


def em_daily(symbol: str, days: int = 800, timeout: int = 20) -> pd.DataFrame:
    """
    东方财富日线。返回**不复权** OHLCV + 由「后复权/不复权」现算的 adj_factor。

    为什么要拉两次: 后复权因子是 PIT-safe(不随未来分红改变), 前复权不是。
    直接取 fqt=1 的前复权结果等于把未来信息灌进历史。
    """
    raw = _em_fetch(symbol, days, fqt=0, timeout=timeout)
    if raw.empty:
        return pd.DataFrame()
    try:
        hfq = _em_fetch(symbol, days, fqt=2, timeout=timeout)
        if not hfq.empty:
            hfq = hfq[["date", "close"]].rename(columns={"close": "close_hfq"})
            raw = raw.merge(hfq, on="date", how="left")
            rc = pd.to_numeric(raw["close"], errors="coerce")
            hc = pd.to_numeric(raw["close_hfq"], errors="coerce")
            # 两列都有效时才算因子, 否则退化为 1.0(不复权等价)
            factor = (hc / rc).replace([float("inf"), -float("inf")], pd.NA)
            raw["adj_factor"] = factor.fillna(1.0).round(6)
            raw = raw.drop(columns=["close_hfq"])
    except Exception:                          # noqa: BLE001
        # 复权因子失败不能拖垮主数据 —— 退化成不复权是可以接受的降级
        raw["adj_factor"] = 1.0
    return raw


# --------------------------------------------------------------------------
# L2  腾讯 fqkline —— 你在 quant-10k 里已验证过的稳定源
# --------------------------------------------------------------------------
_TX_URL = ("https://web.ifzq.gtimg.cn/appstock/app/kline/kline"
           "?param=%s,day,,,%d")          # 不带 qfq => 不复权


def tx_daily(symbol: str, days: int = 800, timeout: int = 20) -> pd.DataFrame:
    """
    腾讯日线。**刻意拉不复权**：
      本文件顶部已说明前复权(qfq)因子会随未来分红回溯改变，属隐性未来函数。
      原实现拉 `fqkline/...qfq` 却把 adj_factor 写成 1.0，与自身声明自相矛盾 ——
      等于把 qfq 数据伪装成"未复权"入库。PIT 安全的复权因子只能由
      eastmoney 的 fqt=0 / fqt=2 两趟构造。
    """
    url = _TX_URL % (symbol.lower(), int(days))
    j = http_json(url, referer="https://gu.qq.com/", timeout=timeout, retries=1)
    node = ((j or {}).get("data") or {}).get(symbol.lower()) or {}
    rows = node.get("day") or node.get("qfqday") or []
    out = []
    for r in rows:
        if len(r) < 6:
            continue
        # 腾讯顺序是 [date, open, close, high, low, volume]，
        # 全部字段都是**字符串**（实测返回 str），必须显式转 float，
        # 否则 volume 会带着 str dtype 一路流到下游并在除法处炸掉。
        try:
            out.append({"date": r[0], "open": float(r[1]), "close": float(r[2]),
                        "high": float(r[3]), "low": float(r[4]),
                        "volume": float(r[5])})
        except (ValueError, TypeError):
            continue
    df = pd.DataFrame(out)
    if not df.empty:
        df["adj_factor"] = 1.0        # 不复权 => 因子恒为 1，语义诚实
        df = normalize_volume(df, "tencent")
    return df


# --------------------------------------------------------------------------
# L3  新浪 —— 需要 Referer
# --------------------------------------------------------------------------
_SINA_URL = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
             "CN_MarketData.getKLineData?symbol=%s&scale=240&ma=no&datalen=%d")


def sina_daily(symbol: str, days: int = 800, timeout: int = 20) -> pd.DataFrame:
    txt = http_text(_SINA_URL % (symbol.lower(), int(days)),
                    referer="https://finance.sina.com.cn",
                    timeout=timeout, retries=1).strip()
    if not txt or txt[0] not in "[{":
        return pd.DataFrame()
    rows = json.loads(txt)
    out = []
    for r in rows:
        try:
            out.append({"date": str(r["day"])[:10], "open": r["open"],
                        "high": r["high"], "low": r["low"], "close": r["close"],
                        "volume": r["volume"]})
        except (KeyError, ValueError):
            continue
    df = pd.DataFrame(out)
    if not df.empty:
        df["adj_factor"] = 1.0
        df = normalize_volume(df, "sina")
    return df


# --------------------------------------------------------------------------
# L4  AKShare (MIT) —— 功能补充: ETF 份额/规模/IOPV/板块/宏观
#     注意: akshare 内部仍是爬虫, 上游一改版就成片失效, 必须在版本上 pin
# --------------------------------------------------------------------------
def ak_daily(symbol: str, days: int = 800, timeout: int = 20) -> pd.DataFrame:
    import akshare as ak                       # 延迟导入: 缺包时不影响前三级
    code = re.sub(r"^(sh|sz|bj)", "", symbol.lower())
    df = ak.fund_etf_hist_em(symbol=code, period="daily",
                             start_date="20150101", end_date="20500101",
                             adjust="hfq")
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns={
        "日期": "date", "开盘": "open", "收盘": "close", "最高": "high",
        "最低": "low", "成交量": "volume", "成交额": "amount", "换手率": "turnover",
    })
    keep = [c for c in ("date", "open", "high", "low", "close",
                        "volume", "amount", "turnover") if c in df.columns]
    df = df[keep].tail(int(days)).copy()
    df["adj_factor"] = 1.0
    return df


# --------------------------------------------------------------------------
# L5  BaoStock (免费) —— 独立第三方, 主要用作交叉校验
# --------------------------------------------------------------------------
def bs_daily(symbol: str, days: int = 800, timeout: int = 20) -> pd.DataFrame:
    """
    BaoStock —— 只支持**个股**, 不支持 ETF/基金 (服务端会返回「股票代码应为9位」)。
    因此它在本方案里的角色是「个股交叉校验源」, 不进 ETF 主链。
    调用方应按 asset_class 决定是否使用, 这里只在摸 FI 个股时才有输出。
    """
    import baostock as bs                      # 延迟导入
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock login failed: {lg.error_msg}")
    try:
        code = symbol.lower().replace("sh.", "").replace("sz.", "")
        prefix = "sh." if symbol.lower().startswith("sh") else "sz."
        rs = bs.query_history_k_data_plus(
            prefix + code,
            "date,open,high,low,close,volume,amount,turn",
            start_date="2015-01-01", frequency="d", adjustflag="1")  # 1=后复权
        rows, fields = [], rs.fields
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        df = pd.DataFrame(rows, columns=fields)
    finally:
        bs.logout()
    if df.empty:
        return pd.DataFrame()
    df = df.rename(columns={"turn": "turnover"})
    df["adj_factor"] = 1.0
    return df.tail(int(days))


# --------------------------------------------------------------------------
# 注册表: 顺序即降级优先级
# --------------------------------------------------------------------------
SOURCES_HTTP: tuple[str, ...] = ("eastmoney", "tencent", "sina")
SOURCES_PIP: tuple[str, ...] = ("akshare", "baostock")

PROVIDERS: dict[str, Callable[[str, int], pd.DataFrame]] = {
    "eastmoney": em_daily,
    "tencent": tx_daily,
    "sina": sina_daily,
    "akshare": ak_daily,
    "baostock": bs_daily,
}

#: 交叉校验优先找「不同族」的源 —— 同族源同时失效的概率远高于异族
CROSS_CHECK_PAIR: tuple[str, str] = ("tencent", "sina")

#: 成交量单位声明。★ 跨源混用会让量纲差 100 倍：
#:   实测 sh510300 同一交易日 tencent=4,958,544(手) vs sina=495,854,381(股)
#: 若不做归一，同一横截面里两套量纲会让 amihud / volume_ratio / liquidity_trend
#: 的 z-score 彻底失真，且**不会在标准化中抵消**。
PROVIDER_VOLUME_UNIT: dict[str, str] = {
    "eastmoney": "share",
    "tencent": "lot",        # qfqday 的 volume 单位是「手」
    "sina": "share",
    "akshare": "share",
    "baostock": "share",
}


def normalize_volume(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """把成交量统一归一到「股」。"""
    if df is None or df.empty or "volume" not in df.columns:
        return df
    if PROVIDER_VOLUME_UNIT.get(source) == "lot":
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce") * 100.0
    return df
