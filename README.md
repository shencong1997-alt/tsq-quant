# TSQ — 天枢量化系统（可执行版）

一套**完全免费**、面向 A 股 / ETF 的量化研究与信号系统。数据获取 100% 走免费源，零 API key，零付费。

```bash
python -m tsq.cli probe            # 1. 探测数据源存活
python -m tsq.cli fetch --all      # 2. 抓取全池
python -m tsq.cli dq               # 3. 数据质量日报（有 FAIL 则非零退出）
python run_report.py               # 4. 跑完整流水线并生成决策报告
python run_report.py --exclude-cross-asset   # R1 存在性检验模式
pytest tests/ -q                   # 5. 69 项不变量测试
```

---

## 一、这套系统解决什么

它不是"又一个回测框架"。它的存在理由是五个具体的、会让人亏钱的失败模式：

| 失败模式 | 为什么危险 | 本系统的防线 |
|---|---|---|
| **偷价** | 用当日收盘价算信号、又用同一收盘价成交，收益全是假的 | `TruncatedFeed` 截断视图 + 次根成交 |
| **静默降级** | 接口返回 200 但内容停在三天前，没有任何异常 | 新鲜度门 + 双源交叉校验 + DQ 日报 |
| **过度拟合** | 参数网格跑遍全样本后挑最优，样本外必崩 | 因子准入卡 + DSR（试验次数来自 ledger） |
| **ETF 当股票做** | ETF 的 T+0 例外、IOPV 溢价、涨跌幅档位全不一样 | 按 `classify_etf` 分派的约束矩阵 |
| **退化不报错** | 池子里有货币 ETF 时，MinVol 会永远选它，收益 2% 但看起来"正常" | `is_cash_like` 默认剔除 |

---

## 二、模块地图

```
tsq/
  core.py        领域类型 · Canon 六条断言 · 交易日 lag · ETF 分类与涨跌幅档位
  providers.py   免费数据源（东财 / 腾讯 / 新浪 / akshare / baostock）
  fabric.py      降级编排 · 健康账 · 交叉校验 · 落盘 · DQ 日报
  engine.py      ★ Court Engine —— 唯一被允许产出对外数字的回测撮合器
  factors.py     因子计算（量价 / 形态 / 拥挤）
  factor_qc.py   因子准入卡 · 对称正交化 · 有效独立维度 · 噪声地板
  metrics.py     绩效口径 · PSR / DSR / MinTRL · Newey-West
  walkforward.py Walk-Forward · Purged K-Fold(+Embargo) · CPCV · 可行性判定
  strategy.py    策略（只声明目标权重，不碰下单）
  risk.py        halt flag · 绝对止损 · 冷静期 · 五条下线判据
  eventlog.py    JSONL 结构化事件日志
  notify.py      信号推送（企业微信 / PushPlus，均免费）
  research_ledger.py  研究自由度记账本（DSR 的 N 来源）
  pipeline.py    端到端编排
  cli.py         probe / fetch / dq
run_report.py    主运行器 → outputs/report-*.md
r1_neutralization.py   R1 资产类别存在性检验
```

依赖严格向下，**无环**。撮合器在内核层，不是外设适配器。

---

## 三、免费数据源与替补方案

### 优先级链

| 级别 | Provider | 类型 | 特点 | 本机实测 |
|---|---|---|---|---|
| L1 | `eastmoney` | HTTP | 字段最全，且**唯一能现场构造 PIT 安全复权因子** | 沙箱封域名，自动降级 |
| L2 | `tencent` | HTTP | 极快极稳（~80ms） | ✅ 800 bars |
| L3 | `sina` | HTTP | 需 Referer | ✅ 800 bars |
| L4 | `akshare` | pip | 1000+ 接口（MIT），用于 ETF 份额/规模等补充 | 依赖东财域名 |
| L5 | `baostock` | pip | 免费免 Token，**仅支持个股不支持 ETF** | ETF 返回空（预期） |

**L1–L3 只用 urllib** —— 即使 pandas/akshare 全崩，只要 Python 还在就能拉到数据。

### 三层替补

1. **健康账自动降权**：连续失败 ≥3 次的源排到链尾，慢源往后放。冗余不是文档承诺，是会自动生效的行为。
2. **网络出口双模式**：`http_text` 依次尝试「系统代理 → 直连」。受限网络里部分金融域名的代理出口会被拒而直连可通 —— 只赌一种模式等于把"换台电脑"变成随机失败。
3. **交叉校验 + 冷备**：主源与**另一个不同的源**比对近 30 日收盘价，差异 >0.5% 占比 >2% 即告警；结果落 Parquet + `manifest.json`（hash / 行数 / 源 / 时间戳）。

### 复权口径 —— 隐性未来函数的老巢

- **前复权 (qfq) 因子会随未来分红回溯改变** → 禁止入库
- **后复权 (hfq) 是 PIT-safe** → 入库

`em_daily` 拉两次（`fqt=0` 不复权 + `fqt=2` 后复权）现场算 `adj_factor = hfq_close / raw_close`，从不采用数据源给的前复权结果。

---

## 四、Court Engine 的五个不变量

```python
# 1. 截断视图 —— 语言级防泄漏，不是"提醒你别看未来"
feeds = {s: TruncatedFeed(df, s, i + 1) for s in ...}

# 2. 次根成交 —— 信号在 bar i 产生，bar i+1 才成交
# 3. 悲观优先 —— 跳空取更差的价；SL 优先于 TP
# 4. ETF 约束 —— T+1 / 涨跌停 / 整手 100 / 成交量裁剪，按标的分类分派
# 5. 守恒律 —— 每个 bar 断言 cash + Σ(pos×px) == equity
```

**成交价口径**：日线的 `open` 是集合竞价成交价，个人 9:25 拿不到，且那是全天失真最大的时点。
所以用 10:00 后 TWAP 的保守代理 `0.30·open + 0.20·high + 0.20·low + 0.30·close`，并在 `assumption_trace` 里写明这是代理。

---

## 五、实测发现（全部是跑出来才知道的）

| # | 问题 | 修复 |
|---|---|---|
| 1 | 交叉校验挑到与主源同一个 provider，自比永远 PASS | `_cross_check(exclude=used_source)` |
| 2 | 新鲜度用自然日 → 国庆天天误报。**会误报的门禁会训练人忽略它** | `trading_lag_days` + universe 众数共识日期 |
| 3 | 尖峰检测统一 11%，但科创/创业板 ETF 涨跌幅上限是 20% | `max_daily_move(symbol)` 按标的分类 |
| 4 | 货币 ETF 的涨跌停档被算成 0 → 每天误判"开盘涨停"→ 零成交 | `price_band()` 返回 None 表示不适用 |
| 5 | ETF 代码前缀 `sz159915` vs `159915` 查表不一致 | 分类表统一只存 6 位裸码 |
| 6 | **持仓但不在新目标里的标的永远不卖** → 后续买入全部"现金不足" | `_execute` 并入 `{targets} ∪ {持仓>0}` |
| 7 | **MinVol 永远选中货币 ETF**（波动≈0）→ 策略退化成持有货币基金 | `is_cash_like` 默认剔除 |
| 8 | `amount` 列全 NaN（免费源不返回成交额）→ 经正交化把 NaN **传染给所有因子** | build_panel 用 `close×volume` 代理；`compute` 丢弃全 NaN 因子 |
| 9 | `f_atr_ratio` 的 `pd.concat` 把列数变 3 倍，破坏横截面对齐 | 改为逐元素取最大 |
| 10 | `_close_at` 每次 `droplevel` 重建 DataFrame → O(n) 变 O(n²) | 预缓存 numpy 数组，耗时 25s → 2s |

---

## 六、最重要的两个实证结论

### R1：MinVol L60 Top1 不是因子 alpha

2023-06 ~ 2026-09，800 bars，13 只 ETF：

| 场景 | 年化 | 夏普 | 超额夏普 |
|---|---|---|---|
| 全池（含黄金/纳指） | 20.24% | 1.10 | **+1.01** |
| 纯 A 股权益（剔除跨资产） | 4.67% | 0.28 | **+0.24** |
| 仅黄金+纳指两只 | **27.00%** | **1.72** | — |

剔除跨资产后 **76% 的超额夏普消失**。所谓"低波因子"实质是跨资产 beta 择时。

### R2：13 只标的的横截面做不了因子研究

两个随机排列的 Spearman 相关方差 = 1/(n-1)。n=13 时纯噪声 IC 标准差已达 **0.289**，
故 ICIR 理论上限 ≈ **0.17**，**低于 0.30 的准入阈值 —— 数学上不可能通过**。

达到 ICIR ≥ 0.30 至少需要 **37 个标的**的横截面。

> 这不是阈值定太严，是横截面太窄。正确处置是**拓宽标的池**，不是下调阈值 —— 下调阈值等于取消质检。

同理，15 个因子的**有效独立维度只有 7.82** —— 一半是冗余的线性组合，却各占一次试验额度。

---

## 七、防过拟合三层防火墙

1. **分割**：Walk-Forward + Purged K-Fold(+Embargo)，且**先判可行性**——样本不够时明确说"不可行"而不是给出无意义的漂亮数字
2. **统计量**：PSR / DSR / MinTRL。DSR 的试验次数 N **必须来自 `research_ledger`，禁止手填**
3. **行为**：参数网格必须在训练段内跑；返回参数邻域分布而非网格最大值

> 实测发现：**PSR 在日频 500 样本下会饱和**（SR=0.5 时 z 已 10.5，PSR≈1.0）。
> 日频长样本上 PSR 几乎没有判别力，**真正有判别力的是 DSR**。
> 而诚实的试验次数会把中等夏普直接判死 —— 这正是"越严谨越不能上线"的机制。

---

## 八、单人操盘的真实风控

这里刻意只留四条，不做机构排场（无 KMS、无 desk/firm 两级开关、无秒级侧写）：

1. **HaltFlag** —— 磁盘文件而非内存变量。进程崩了 flag 还在
2. **绝对金额止损** —— 不是百分比。百分比挡不住连续小亏
3. **24 小时冷静期** —— 治"回撤期改参数"，单人最大的系统性风险
4. **五条下线判据** —— 包括"跑够 MinTRL 还没达标就该停"，即 MinTRL 反过来用

---

## 九、当前状态

```
单元测试        69 passed
静态检查        ruff (E9,F) All checks passed
DQ 日报         13/13 PASS
端到端          ~26s，产出 outputs/report-*.md
决策门          CONDITIONAL (3/4)
数据成本        ¥0
```

---

## 十、License 与合规

| 组件 | License | 商用 |
|---|---|---|
| 本项目 | MIT | ✅ |
| pandas / numpy / pyarrow / scipy | BSD-3 / Apache-2.0 | ✅ |
| chinesecalendar | MIT | ✅ |
| AKShare | MIT | ✅ 代码可商用 |
| BaoStock | BSD-3 | ✅ |

CI 含 **License 门禁**：扫描依赖树并断言禁止列表（GPL/AGPL/LGPL/BUSL/非商用）为空。

⚠️ **代码 License ≠ 数据使用权**。AKShare 的 MIT 覆盖的是它的**代码**，对抓回来的数据零覆盖，
且 README 声明 "for academic research purpose"。**公司成立是这道分界线的触发点** ——
应在设立主体前签妥持牌数据源，而不是事后补救。

另注：`kernc/backtesting.py` 是 **AGPL-3.0**。本项目没有依赖它（本系统自带 Court Engine）；
若将来要用它做交叉校验，只能作为**外部独立进程**比对结果，不得把源码引入本仓库。
