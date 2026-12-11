# -*- coding: utf-8 -*-
"""TSQ data layer —— 免费 A 股/ETF 数据方案。"""
from .core import (AssetClass, CanonError, DataStaleError, Instrument,
                   ProviderExhausted, Signal, assert_canon, canon_frame,
                   check_freshness)
from .fabric import DataFabric, FetchReport
from .providers import (PROVIDERS, SOURCES_HTTP, SOURCES_PIP,
                        CROSS_CHECK_PAIR, em_daily, tx_daily, sina_daily,
                        ak_daily, bs_daily)

__version__ = "0.1.0"
__all__ = [
    "AssetClass", "Instrument", "Signal",
    "CanonError", "DataStaleError", "ProviderExhausted",
    "assert_canon", "canon_frame", "check_freshness",
    "DataFabric", "FetchReport",
    "PROVIDERS", "SOURCES_HTTP", "SOURCES_PIP", "CROSS_CHECK_PAIR",
    "em_daily", "tx_daily", "sina_daily", "ak_daily", "bs_daily",
]
