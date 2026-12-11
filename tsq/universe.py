# -*- coding: utf-8 -*-
"""
TSQ 标的池 —— 单一事实来源（single source of truth）。

为什么单独成模块：
  之前 universe 被硬编码在 pipeline.py / r1_neutralization.py / cli.py 三处，
  扩池时极易三处不一致。这里集中定义，其余一律 import。

设计原则（v2.0 §1.3 / §4）：
  - 横截面宽度 ≥ 37 只，因子准入卡的噪声地板才可被克服
    （n=13 时 ICIR 理论上限仅 0.17，< 0.30 准入线，数学上不可能过卡）。
  - 跨资产（债券/商品/跨境/QDII）与 A 股权益同池，才能把「低波因子」和
    「跨资产 beta 择时」分离开来（R1 检验的前提）。
  - 货币 ETF 单列，轮动池必须剔除（见 core.is_cash_like）。

每一只都带 asset 分类，供策略按类别过滤（如「纯 A 股权益」模式）。
"""
from __future__ import annotations

from typing import Iterable

# --------------------------------------------------------------------------
# 分类常量
# --------------------------------------------------------------------------
BROAD = "broad"              # 宽基 A 股
SECTOR = "sector"            # 行业 / 主题 A 股
BOND = "bond"                # 债券 ETF
COMMODITY = "commodity"      # 商品 ETF（黄金/豆粕/有色/能化）
CROSS = "cross_border"       # 跨境 / QDII
REIT = "reit"                # 基础设施 REITs
MONEY = "money"              # 货币 ETF（类现金）

# (symbol, name, asset)
_RAW: list[tuple[str, str, str]] = [
    # ---- 宽基 A 股（9）----
    ("sh510300", "沪深300ETF", BROAD),
    ("sh510500", "中证500ETF", BROAD),
    ("sh510050", "上证50ETF", BROAD),
    ("sz159915", "创业板ETF", BROAD),
    ("sh588000", "科创50ETF", BROAD),
    ("sz159901", "深证100ETF", BROAD),
    ("sh510880", "红利ETF", BROAD),
    ("sh512100", "中证1000ETF", BROAD),
    ("sh515800", "中证800ETF", BROAD),
    # ---- 行业 / 主题 A 股（16）----
    ("sh512480", "半导体ETF", SECTOR),
    ("sh512880", "证券ETF", SECTOR),
    ("sh512170", "医疗ETF", SECTOR),
    ("sh512690", "酒ETF", SECTOR),
    ("sh515790", "光伏ETF", SECTOR),
    ("sh512660", "军工ETF", SECTOR),
    ("sh512800", "银行ETF", SECTOR),
    ("sh515030", "新能源车ETF", SECTOR),
    ("sh512010", "医药ETF", SECTOR),
    ("sz159928", "消费ETF", SECTOR),
    ("sh512400", "有色金属ETF", SECTOR),
    ("sh515220", "煤炭ETF", SECTOR),
    ("sh512980", "传媒ETF", SECTOR),
    ("sh561120", "家电ETF", SECTOR),
    ("sz159869", "游戏ETF", SECTOR),
    ("sh515000", "科技ETF", SECTOR),
    # ---- 债券（4）----
    ("sh511010", "国债ETF", BOND),
    ("sh511260", "十年国债ETF", BOND),
    ("sh511380", "可转债ETF", BOND),
    ("sh511180", "上证转债ETF", BOND),
    # ---- 商品（4）----
    ("sh518880", "黄金ETF", COMMODITY),
    ("sz159980", "有色ETF", COMMODITY),
    ("sz159985", "豆粕ETF", COMMODITY),
    ("sz159981", "能源化工ETF", COMMODITY),
    # ---- 跨境 / QDII（6）----
    ("sh513100", "纳指ETF", CROSS),
    ("sh513500", "标普500ETF", CROSS),
    ("sh513180", "恒生科技ETF", CROSS),
    ("sh513520", "日经ETF", CROSS),
    ("sh513050", "中概互联ETF", CROSS),
    ("sz159920", "恒生ETF", CROSS),
    # ---- REITs（2）----
    ("sh508000", "中金普洛斯REIT", REIT),
    ("sz180101", "博时蛇口REIT", REIT),
    # ---- 货币（1，轮动池剔除）----
    ("sh511990", "华宝添益", MONEY),
]

#: symbol -> name
UNIVERSE: dict[str, str] = {s: n for s, n, _ in _RAW}

#: symbol -> asset 分类
ASSET: dict[str, str] = {s: a for s, _, a in _RAW}


def by_asset(*assets: str) -> dict[str, str]:
    """取指定分类的标的池。例：by_asset(BROAD, SECTOR)。"""
    if not assets:
        return dict(UNIVERSE)
    return {s: n for s, n, a in _RAW if a in assets}


def equity_universe() -> dict[str, str]:
    """纯 A 股权益（宽基 + 行业），不含跨资产。用于 R1 纯 A 股对照。"""
    return by_asset(BROAD, SECTOR)


def cross_asset_set() -> set[str]:
    """跨资产标的集合：债券 + 商品 + 跨境 + REIT。"""
    return set(by_asset(BOND, COMMODITY, CROSS, REIT).keys())


def cash_like_set() -> set[str]:
    return set(by_asset(MONEY).keys())


def eligible_rotation_pool() -> dict[str, str]:
    """可进入轮动的标的（剔除货币）。"""
    return {s: n for s, n in UNIVERSE.items() if ASSET[s] != MONEY}


def asset_of(symbol: str) -> str:
    return ASSET.get(symbol, "unknown")


# 兼容性别名：早期代码引用 _UNIVERSE
_UNIVERSE = UNIVERSE
