# -*- coding: utf-8 -*-
"""
TSQ core: 领域类型 + Canon 契约与其强制断言。

这一层是 v2.0 计划里四条「必须保留的护城河」之一，也是全项目性价比最高的一块。
对外只有两个作用:
    1. 定义全系统唯一的一套领域词汇 (Instrument / Bar / Signal)
    2. 提供一个不能绕过的数值校验门 (assert_canon)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

import pandas as pd
import numpy as np

__all__ = [
    "AssetClass", "Instrument", "Signal",
    "CanonError", "DataStaleError", "ProviderExhausted",
    "CANON_COLUMNS", "canon_frame", "assert_canon",
    "check_freshness", "trading_lag_days", "classify_etf",
    "max_daily_move", "price_band", "is_cash_like",
]


# --------------------------------------------------------------------------
# ETF 分类与涨跌幅上限 —— v2.0 §4.3 的核心: ETF 的约束跟股票不是一回事
# --------------------------------------------------------------------------
#: 适用 20% 涨跌幅的 ETF（跟踪科创/创业板指数的）。一律只存 6 位裸代码,
#: 避免 sh/sz 前缀不一致导致查不到 (这正是之前 DQ 误报的原因)。
#: 注意: 深证100(159901) 是主板宽基, 涨跌幅 10%, 不在此列。
_CHINEXT_STAR_CODES = {
    "588000": "科创50", "588080": "科创板50", "588200": "科创芯片",
    "588300": "双创50", "159915": "创业板", "159952": "创业板50",
    "1599150": "创业板指",
}
#: 货币 ETF 价格锚定 100 元, 日内几乎不动 —— 用统一阈值会全是假告警
_MONEY_CODES = {"511990", "511880", "511660", "511130", "159001", "511700"}
#: QDII/跨境 ETF 跟随标的指数, 无 A 股意义上的"板块"概念
_CROSS_BORDER_CODES = {"513100", "513050", "513500", "159941",
                       "513180", "159920", "513520", "159866"}
#: 商品 ETF（黄金/有色/豆粕/能化）。518 开头 + 部分 159 开头
_COMMODITY_CODES = {"518880", "159980", "159981", "159985"}
#: 债券 ETF 前缀（511xxx 中除货币外）
_BOND_PREFIX = ("5110", "5111", "5112", "5113")


def classify_etf(symbol: str) -> AssetClass:
    """6 位代码 -> AssetClass。这是所有 ETF 差异化约束的分派入口。"""
    code = symbol[-6:]
    if code in _MONEY_CODES:
        return AssetClass.ETF_MONEY
    if code in _COMMODITY_CODES or code.startswith("518"):   # 黄金等商品 ETF
        return AssetClass.ETF_COMMODITY
    if code in _CROSS_BORDER_CODES:
        return AssetClass.ETF_CROSS_BORDER
    if code.startswith("511") and code not in _MONEY_CODES:  # 债券 ETF
        return AssetClass.ETF_BOND
    if code in _CHINEXT_STAR_CODES:
        return AssetClass.ETF_EQUITY          # 但限制档不同, 见 max_daily_move
    return AssetClass.ETF_EQUITY


def is_cash_like(symbol: str) -> bool:
    """
    是否「类现金」标的（货币 ETF）。

    **必须从轮动池剔除**，这是一个会让策略静默退化的陷阱：
    货币 ETF 价格锚定 100 元、日内波动近乎为零，任何"最低波动率 Top1"规则
    在含它的池子里都会**永远选中它** —— 策略退化成"持有货币基金"，
    回测显示年化约 2%，而你可能以为自己跑的是权益轮动。

    更危险的是它不会报错：回测照常出净值曲线，只是收益低得离谱，
    很容易被归因成"因子失效"而不是"选池问题"。
    """
    return classify_etf(symbol) is AssetClass.ETF_MONEY


def price_band(symbol: str) -> float | None:
    """
    真实涨跌停档位。**返回 None 表示该标的不适用涨跌停约束。**

    为什么必须与 max_daily_move 分开：
      货币 ETF 用 max_daily_move=0.5%，若直接减容差会得到 band=0，
      于是 open >= prev_close 就判定"开盘涨停" —— 而货币 ETF 价格锚定 100 元、
      常态就是小幅高于前收，结果每天都拒买单。这个 bug 静默地把策略变成零成交。
      货币 ETF 根本不存在 A 股意义上的涨跌停，应当整体跳过该项检查。
    """
    if classify_etf(symbol) is AssetClass.ETF_MONEY:
        return None
    if symbol[-6:] in _CHINEXT_STAR_CODES:
        return 0.20
    return 0.10


def max_daily_move(symbol: str) -> float:
    """
    单日合理最大涨跌幅, 用于尖峰脏值检测的**分标的闸门**。

    为什么不能统一用 11%:
      - 科创50 / 创业板 ETF 涨跌幅上限就是 20% (2024-10-08 创业板单日 +15% 是真实的)
      - 货币 ETF 价格锚定 100 元, 日内波动常态 <0.02%
    天天误报的检测会训练人忽略它 —— 与新鲜度门是同一个教训。
    """
    ac = classify_etf(symbol)
    if ac == AssetClass.ETF_MONEY:
        return 0.005                     # 0.5%, 货币 ETF 超过即属异常
    if symbol[-6:] in _CHINEXT_STAR_CODES:
        return 0.205                     # 20% + 容差
    return 0.105                         # 主板/行业/QDII 主流 10% + 容差


# --------------------------------------------------------------------------
# 领域类型
# --------------------------------------------------------------------------
class AssetClass(str, Enum):
    # 普通股票
    EQUITY = "EQUITY"
    # 宽基 / 行业 ETF
    ETF_EQUITY = "ETF_EQUITY"
    # 跨境 ETF (QDII, 纳指/恒生/日经等) —— T+0 例外, 溢价风险最高
    ETF_CROSS_BORDER = "ETF_CROSS_BORDER"
    # 商品 ETF (黄金/豆粕/有色) —— 部分 T+0
    ETF_COMMODITY = "ETF_COMMODITY"
    # 债券 ETF
    ETF_BOND = "ETF_BOND"
    # 货币 ETF (511xxx 华宝添益等) —— T+0, 价格锚定 100, 成本口径完全不同
    ETF_MONEY = "ETF_MONEY"
    LOF = "LOF"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Instrument:
    """合约/标的定义。加冻结缓存 dataclass 而非可变对象, 防止运行期被污染。"""
    symbol: str                      # sh510300
    name: str = ""
    asset_class: AssetClass = AssetClass.UNKNOWN
    board: str = ""                  # MAIN / CHINEXT / STAR / BSE
    is_st: bool = False
    list_date: str | None = None
    delist_date: str | None = None

    @property
    def code(self) -> str:
        return self.symbol[2:]

    @property
    def exchange(self) -> str:
        return self.symbol[:2].upper()


@dataclass(frozen=True)
class Signal:
    """L2 -> L1 的唯一窄接口。策略只允许说「我要多少」, 不许碰下单。"""
    decision_ts: pd.Timestamp
    symbol: str
    target_weight: float
    confidence: float = 1.0
    meta: dict = field(default_factory=dict)


class OrderState(str, Enum):
    """订单状态机 —— 非法迁移在入口拒绝, 不做静默纠正。"""
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


#: 合法迁移表。任何不在表内的迁移都是 bug, 直接抛异常。
LEGAL_TRANSITIONS: dict[str, set[str]] = {
    OrderState.PENDING: {OrderState.SUBMITTED, OrderState.CANCELLED, OrderState.REJECTED},
    OrderState.SUBMITTED: {OrderState.PARTIALLY_FILLED, OrderState.FILLED,
                           OrderState.CANCELLED, OrderState.REJECTED},
    OrderState.PARTIALLY_FILLED: {OrderState.FILLED, OrderState.CANCELLED,
                                  OrderState.REJECTED},
    OrderState.FILLED: set(),
    OrderState.CANCELLED: set(),
    OrderState.REJECTED: set(),
}


@dataclass
class Order:
    cl_ord_id: str
    ts: pd.Timestamp
    symbol: str
    side: str                       # BUY / SELL
    qty: int                        # 份额(已整手)
    limit_price: float | None = None
    state: str = OrderState.PENDING
    filled_qty: int = 0
    filled_price: float = 0.0
    reason: str = ""                # 拒单/撤销原因, 事后归因必需

    def transition(self, new: str) -> None:
        if new not in LEGAL_TRANSITIONS.get(self.state, set()):
            raise ValueError(f"非法状态迁移 {self.state} -> {new} (order={self.cl_ord_id})")
        self.state = new


@dataclass
class Fill:
    """
    成交记录。assumption_trace 是本设计的核心字段:
    它必须记录「为什么是这个价」以及「决策时刻的完整状态」,
    否则事后无法复现, M7 的回测-实盘核对就无从做起。
    """
    trace_id: str
    cl_ord_id: str
    ts: pd.Timestamp
    symbol: str
    side: str
    qty: int
    price: float
    fee: float
    assumption_trace: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# 异常
# --------------------------------------------------------------------------
class CanonError(AssertionError):
    """数据违反 Canon 契约。统一用 AssertionError 子类, 方便 pytest 捕获。"""


class DataStaleError(RuntimeError):
    """数据不够新鲜, 禁止用于决策。"""


class ProviderExhausted(RuntimeError):
    """所有数据源均失败。"""


# --------------------------------------------------------------------------
# Canon 契约
# --------------------------------------------------------------------------
CANON_COLUMNS: tuple[str, ...] = (
    "open", "high", "low", "close",
    "volume", "amount",
    "adj_factor",       # >0, 永远存在; 不复权时为 1.0
    "turnover",         # 换手率 %, 可 NaN
)

#: 数值类型必须统一, 禁止混进 object / Decimal / str
CANON_DTYPES: dict[str, str] = {
    "open": "float64", "high": "float64", "low": "float64", "close": "float64",
    "volume": "float64", "amount": "float64",
    "adj_factor": "float64", "turnover": "float64",
}

_RE_SYMBOL = re.compile(r"^(sh|sz|SH|SZ)?\d{6}$")


def canon_frame(
    rows: Iterable[dict] | pd.DataFrame,
    symbol: str,
    strict: bool = True,
) -> pd.DataFrame:
    """
    把任意 provider 的裸结果转成 Canon 契约帧。

    索引  : (date, ticker) MultiIndex
    列    : CANON_COLUMNS, 英文 snake_case
    dtype : 按 CANON_DTYPES 强制

    strict=True 时任何畸形行都会被直接剔除而不是填空 —— 静默补 0 比缺失更危险。
    """
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if df.empty:
        return _empty_canon()

    # --- 列名归一: 兼容各家 provider 的中文/大写列名 ---
    rename = {}
    for c in df.columns:
        lc = str(c).strip().lower()
        rename[c] = {
            "日期": "date", "date": "date", "trade_date": "date", "day": "date",
            "开盘": "open", "open": "open",
            "收盘": "close", "close": "close",
            "最高": "high", "high": "high",
            "最低": "low", "low": "low",
            "成交量": "volume", "volume": "volume",
            "成交额": "amount", "amount": "amount",
            "换手率": "turnover", "turnover": "turnover",
            "振幅": "amplitude", "涨跌幅": "pct_chg", "涨跌额": "chg",
        }.get(lc, lc)
    df = df.rename(columns=rename)

    if "date" not in df.columns:
        raise CanonError(f"[{symbol}] 缺少 date 列, 原始列={list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    for col in CANON_COLUMNS:
        if col not in df.columns:
            df[col] = 1.0 if col == "adj_factor" else np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- 主键去重: 保留最后一条 (后到的更正优先) ---
    df = df.drop_duplicates(subset=["date"], keep="last")

    df["ticker"] = symbol
    df = df.set_index(["date", "ticker"]).sort_index()

    out = df[list(CANON_COLUMNS)].astype(CANON_DTYPES)

    if strict:
        violations = assert_canon(out, symbol, raise_on_fail=False)
        if violations:
            bad = out.loc[_bad_mask(out)]
            out = out.drop(index=bad.index)
    return out


def _empty_canon() -> pd.DataFrame:
    idx = pd.MultiIndex.from_arrays(
        [pd.to_datetime([]), pd.Series([], dtype="object")],
        names=["date", "ticker"],
    )
    return pd.DataFrame(columns=list(CANON_COLUMNS), index=idx).astype(CANON_DTYPES)


def _bad_mask(df: pd.DataFrame) -> pd.Series:
    """违反硬约束的行。NaN 不在这里判, 交给调用方按策略处理。"""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    m = (
        (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)          # 非正价格
        | (h < np.maximum(o, c))                            # high 没包住 OC
        | (l > np.minimum(o, c))                            # low 没包住 OC
        | (df["adj_factor"] <= 0)                           # 复权因子非正
        | (df["volume"] < 0) | (df["amount"] < 0)
    )
    return m.fillna(True)


def assert_canon(
    df: pd.DataFrame,
    symbol: str = "",
    raise_on_fail: bool = True,
) -> list[str]:
    """
    Canon 六条硬断言 (+主键/列/dtype)。返回违规描述列表。

    这是唯一一处「所有数据进内核前必过」的门。
    其中 adj_factor>0 一条即可拦住 AKShare 已知的后复权脏值 bug
    (600734 出现过 open/close = -0.13 / -0.53, 振幅 407.69)。
    """
    v: list[str] = []

    if df.empty:
        v.append("空帧")
        if raise_on_fail:
            raise CanonError(f"[{symbol}] " + "; ".join(v))
        return v

    # 1) 列名
    missing = set(CANON_COLUMNS) - set(df.columns)
    if missing:
        v.append(f"缺列 {sorted(missing)}")

    # 2) 索引
    if not isinstance(df.index, pd.MultiIndex) or list(df.index.names) != ["date", "ticker"]:
        v.append("索引必须是 MultiIndex(date, ticker)")

    # 3) dtype
    for col, dt in CANON_DTYPES.items():
        if col in df.columns and df[col].dtype != dt:
            v.append(f"{col} dtype={df[col].dtype} 应为 {dt}")

    # 4) 主键唯一
    if df.index.duplicated().any():
        v.append("主键 (date,ticker) 重复")

    # 5) 数值域
    if set(CANON_COLUMNS) <= set(df.columns):
        bad = int(_bad_mask(df).sum())
        if bad:
            v.append(f"{bad} 行违反价格/复权硬约束")

    # 6) OHLC 不得为 NaN (volume/amount/turnover 允许 NaN)
    core = [c for c in ("open", "high", "low", "close") if c in df.columns]
    if core:
        nan_rows = int(df[core].isna().any(axis=1).sum())
        if nan_rows:
            v.append(f"{nan_rows} 行 OHLC 含 NaN")

    if v and raise_on_fail:
        raise CanonError(f"[{symbol}] " + "; ".join(v))
    return v


def trading_lag_days(last_bar: pd.Timestamp, today: pd.Timestamp | None = None) -> int:
    """
    交易日口径的滞后天数 —— 这里必须推翻"自然日"的直觉。

    国庆/春节会让自然日滞后直接到 7~10 天, 若用自然日做新鲜度阈值:
      - 放假第一天就会被判 stale, 全天误报
      - 判断失效几次之后人就会习惯性忽略它, 于是真正的 stale 也漏了
    一个会误报的门禁比没有门禁更危险, 因为它训练你忽略告警。

    优先用 chinese_calendar(MIT) 精确节假日表; 缺包时退化为"跳过周末"的近似。
    """
    today = (pd.Timestamp(today) if today is not None else pd.Timestamp.today()).normalize()
    last = pd.Timestamp(last_bar).normalize()
    if last >= today:
        return 0
    try:
        import chinese_calendar as cc
        n = 0
        d = last.date()
        end = today.date()
        while d < end:
            d += pd.Timedelta(days=1)
            if cc.is_workday(d):
                n += 1
        return n
    except Exception:                              # noqa: BLE001
        return int(len(pd.bdate_range(last + pd.Timedelta(days=1), today)))


def check_freshness(
    df: pd.DataFrame,
    symbol: str = "",
    max_lag_days: int = 3,
    today: pd.Timestamp | None = None,
    market_last_bar: pd.Timestamp | None = None,
) -> None:
    """
    新鲜度门禁。比"拉不到数据"危险十倍的是**用旧数据算今天的信号**:
    接口返回 200, 内容却停在三天前 —— 没有任何异常, 但你据此下单了。

    max_lag_days 默认 3 (交易日口径, 不是自然日)。

    market_last_bar: universe 内其它标的推断出的市场共识日期。
        若本标的 >= 市场共识日期, 说明是全市场休市, 不算 stale。
        这条依赖 ((换取)) 的是零配置: 不依赖节假日表的维护及时性。
    """
    if df.empty:
        raise DataStaleError(f"[{symbol}] 数据为空")
    last = df.index.get_level_values("date").max()
    today_ts = (pd.Timestamp(today) if today is not None else pd.Timestamp.today()).normalize()

    if market_last_bar is not None and last >= pd.Timestamp(market_last_bar):
        return                                     # 已与市场共识对齐 => 是休市而非过期

    lag = trading_lag_days(last, today_ts)
    if lag > max_lag_days:
        kind = "交易日" if _cc_available() else "工作日(近似)"
        raise DataStaleError(
            f"[{symbol}] 数据过期: 最后 {last.date()}, 滞后 {lag} 个{kind} "
            f"> 阈值 {max_lag_days}"
        )


def _cc_available() -> bool:
    try:
        import chinese_calendar  # noqa: F401
        return True
    except Exception:                              # noqa: BLE001
        return False
