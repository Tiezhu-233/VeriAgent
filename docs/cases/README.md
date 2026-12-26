# VeriAgent 2.0 离线验收记录

2026-12-27 · Windows · Python 3.12 · 基线 `dev/0ee1b4a`。打开[演示页](../index.html#replay)切换五个合成案例。全部引用均来自仓库内的合成响应。使用的域名和图库标记仅供测试。

## 离线回归索引

在项目根目录运行 `python -m pytest -q tests`。本机共通过 62 项测试。Starlette 测试客户端给出一条关于 httpx 的弃用提醒。以下是方案中十组场景的主要断言和测试入口。

| 编号 | 复核内容 | 测试 |
|---|---|---|
| R01 | 默认、显式路径、等价 JSONL 的 ID 一致，限制样本数在推理前生效 | [加载](../../tests/test_loaders.py)、[对照推理](../../tests/test_inference.py) |
| R02、R03 | 三种格式回填、改错、缺行、重复与无效标签 | [评分](../../tests/test_eval_roundtrip.py)、[严格模式](../../tests/test_cli.py) |
| R04 | 空检索后重复肯定、五条相同摘要都不能定案 | [判定](../../tests/agent/test_finalize.py)、[同源去重](../../tests/retrieval/test_sources.py) |
| R05 | 引文须出现在对应模型调用可见的原文中，篡改后校验失败 | [判定](../../tests/agent/test_finalize.py)、[回放审计](../../tests/test_cli.py) |
| R06 | 超时、非法动作、重试、回退和总预算 | [失败分类](../../tests/test_failures.py)、[工具参数](../../tests/agent/test_contracts.py)、[预算](../../tests/agent/test_budget.py) |
| R07 | 第二次判读能引用第六条关键反证，后来的无关内容不会挤占窗口 | [跨轮选择](../../tests/retrieval/test_selection.py) |
| R08 | 同图早期来源、未确认近似图、缺图和服务超时 | [图片溯源](../../tests/vision/test_provenance.py) |
| R09 | 并行任务隔离、取消、幂等提交、权限和重启恢复 | [交错执行](../../tests/agent/test_isolation.py)、[任务服务](../../tests/api/test_jobs.py) |
| R10 | 重复回放、缺失快照、中断续跑和输入指纹变化 | [回放](../../tests/test_replay.py)、[清单保护](../../tests/test_cli.py) |

## 数据与评分

本次直接读取仓库中的 Qwen 文件，未启动模型推理。测试集有 76 条 True、41 条 False、21 条 Unverifiable。三种结果结构各回填 138 条标准标签，均匹配并正确 138 条。改错一条为 137/138。删除、重复、无法解析或运行失败均阻止严格验收。全猜 True 的参照为 76/138。

普通训练集与 RAG 训练集各 770 条，ID 交集 613，两边各有 157 条独有记录。普通训练与测试 ID 交集为零，有一组归一化命题文本重合，需结合事件日期复核。现有文件不能确认所有事件组，也缺少对应原图。切分检查不会根据同名标题自动删样本。

历史 LoRA 页面列出的基线 42.75% 和微调 59.42% 仅用于保留实验历史，原评测日期未记录。历史普通 RAG 的两份 `inference_with_context_*.json` 各有 56 条，旧报告记录匹配 24 条。用本次固定的 138 个 ID 重新连接，每份匹配 3 条，另外 53 条未匹配。历史自由文本若缺少明确枚举，计入解析失败。三者不能用于推断新 Agent 的模型收益。

## 同一命题的三种结果

运行 `python examples/replay.py`。以下三例都询问档案馆是否于 2018 年开放。

| 场景 | 实际动作 | 结论和停止原因 | 可核对记录 |
|---|---|---|---|
| archive | 检索、读取、判读 | True · evidence_sufficient | `ec7d27bb63b1a1efa` 正文明确写有 2018 年 5 月 3 日 |
| missing | 空检索、两次 True | Unverifiable · missing_citations | 旧分支可能直接定案，现保留原始预测并说明缺少可见正文 |
| timeout | 工具超时 | failed · provider_timeout | 无事实标签，模型调用为零 |

```bash
python run_agent_fact_check.py --config config/profiles/replay.yaml --output runs/archive-check/results.jsonl
python run_agent_fact_check.py --config config/profiles/replay.yaml --input tests/fixtures/failure.jsonl --output runs/failure-check/results.jsonl
```

第二条命令应返回退出码 1。查看对应目录的 `traces/` 与 `results.jsonl`。回放命中计入缓存，外部请求数为零。

## 反证与旧图

```bash
python run_agent_fact_check.py --config config/profiles/replay.yaml --input tests/fixtures/six.jsonl --output runs/six-check/results.jsonl
python run_agent_fact_check.py --config config/profiles/vision.yaml --output runs/image-check/results.jsonl
```

- 两轮各三条材料，窗口五条。第六条反证 `e46d2c5df171d4678` 在第二次判读可见，引用关联调用编号 2。替换成无关材料时不会靠新旧顺序抢到位置。
- 命题声称图片拍于 2025 年 7 月。图库测试图案在合成来源页的发布日期为 2023 年 4 月 2 日，引用 `e7cdf0ecfa3fa3602` 仅反驳拍摄时间。灾情和实际拍摄日期仍待核查。脚本模型未接收像素，故 `image_used=false`，本地图库调用记在 `vision_calls`。
- 当前图库使用差值哈希与缩略图色差召回，0.90 是候选阈值。只有文件一致或在已核对衍生文件列表内才确认同图。原图通过，缩放和裁剪各漏确认一次，另一张不同图未误确认。该合成测试不能校准真实图库阈值。OCR 与外部图片溯源未实测。

## 固定动作的对照演练

运行 `python scripts/run_benchmark.py --config config/benchmarks/replay.yaml --split val --resume`，查看 `runs/benchmark/val/paired.json`。取 archive、missing、six 三个合成样本，固定模型输出与检索响应。下面的结果用于检查控制流。真实策略实验需独立语料和实际运行的模型。

| 组 | 原始标签命中 | 通过正式规则后命中 | 平均模型调用 | six 的结果 |
|---|---:|---:|---:|---|
| A 无检索 | 1/3 | 不适用 | 1.00 | 禁止补搜 |
| B 单轮 | 1/3 | 2/3 | 1.00 | 禁止补搜 |
| C 多轮 | 1/3 | 2/3 | 2.00 | 缺少第三次判读快照 |
| D 仅开规划 | 1/3 | 2/3 | 2.00 | 缺少第三次判读快照 |
| D 仅开重排 | 2/3 | 3/3 | 1.67 | 反证可见 |
| D 规划和重排 | 2/3 | 3/3 | 1.67 | 反证可见 |

B 到 C 的原始分类有一条保持正确、一条保持错误、一条两边均失败。C 到 D 有一条从失败恢复，另两条状态不变。关闭重排时，模型请求引用不可见的第六条，程序要求修复。缺少第三次模型快照时按 `replay_miss` 停止，不会改用网络。E 组需要同一图文子集，尚无真实配对结果。

## 本地 API 并发验证

`python scripts/load_replay.py --count 16` 使用进程内 ASGI TestClient、独立临时 SQLite 数据库和固定的 archive 响应。启用 tracemalloc，耗时包括 HTTP 测试客户端、轮询和落盘。以下为单次采样，P95 采用最近秩。

| 并发 | 成功 | 模型平均排队 ms | P50 ms | P95 ms | 任务/秒 | Python 峰值字节 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16/16 | 0.01 | 218.93 | 270.86 | 4.29 | 1102898 |
| 4 | 16/16 | 0.50 | 552.80 | 860.64 | 5.97 | 673913 |
| 8 | 16/16 | 1.09 | 1029.05 | 3042.24 | 5.17 | 1101482 |

这里只验证本机调度。未测真实 GPU 显存、云服务延迟、线上吞吐和容器性能。任务取消只能阻止新调用并丢弃迟到响应，无法撤销已经发给服务商的请求。

## 仍需外部材料的验收

`scripts/prepare_review.py` 从 137 条验证数据中每类选取 8 条，优先含数字的命题，再按 ID 指纹排序。24 条均待人工补充日期、图片归属和独立证据，当前独立标注覆盖率为 0/24。该开发样本不可作为未见测试集。

本次没有真实模型、完整权重、可授权图库和带日期的独立评测语料。引文存在、片段位置、时间和同源分组可以自动审查，语义支持、证据合格且正确率、无依据定案率和 Recall@K 仍需人工标注。未进行重训、线上搜索、多智能体或分布式改造。详见[安装与运行说明](../../README.md)。
