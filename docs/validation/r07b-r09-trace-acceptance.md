# R07b/R09 端到端请求轨迹验收方案

基于 `main@7228e75` 的代码盘点。首轮交付目标是为同一组 Qwen3.6 文本请求，分别核对 baseline、DFlash 和原生 MTP 的服务端产出、阶段计时和资源边界。验收分为离线导入与归约、匹配环境下的服务采集。本文给出离线验收数据和上机条件。离线导入、TTFT 和采集重放已通过人工轨迹验收。实际服务采集和部署判定仍需匹配环境。

## 当前可复用的实现

| 实现 | 现有用途和边界 |
| --- | --- |
| [`execute/reduce.py`](https://github.com/PiratePai/simverse/blob/7228e7505273ae66b99ea66c5fabb94ebfd54a66/simverse/execute/reduce.py#L12-L133) 与 [V08 人工轨迹测试](https://github.com/PiratePai/simverse/blob/7228e7505273ae66b99ea66c5fabb94ebfd54a66/tests/test_metrics_v08.py#L26-L67) | 可复用窗口事件计数、请求平均 ITL、最近秩分位和 busy 区间并集。完成请求计数、吞吐与 goodput 共用窗口判定，手算样本已补跨窗回归。离线入口在请求层计算 TTFT 和组合 SLO，复用窗口、吞吐、平均 ITL 与分位数归约。 |
| [`execute/validate.py`](https://github.com/PiratePai/simverse/blob/7228e7505273ae66b99ea66c5fabb94ebfd54a66/simverse/execute/validate.py#L17-L79) 与 [`resource_core.py`](https://github.com/PiratePai/simverse/blob/7228e7505273ae66b99ea66c5fabb94ebfd54a66/simverse/execute/resource_core.py#L111-L146) | 事件核可核对依赖、资源互斥和消息顺序，主要输入为仿真事件。并发采集的区间只有在独占资源和时钟语义明确时才使用对应互斥检查。 |
| [`ResultBundle`](https://github.com/PiratePai/simverse/blob/7228e7505273ae66b99ea66c5fabb94ebfd54a66/simverse/contracts/run.py#L49-L93) 与 [trace CSV 导出](https://github.com/PiratePai/simverse/blob/7228e7505273ae66b99ea66c5fabb94ebfd54a66/simverse/exports.py#L67-L77) | 已有结果身份和仿真轮事件导出。现有 CSV 缺少请求到达、提交输出、失败状态及观测窗口，无法还原服务端指标。 |
| [`methods/acceptance.py`](https://github.com/PiratePai/simverse/blob/7228e7505273ae66b99ea66c5fabb94ebfd54a66/simverse/methods/acceptance.py#L78-L125) 与 [Ascend 蒸馏工具](https://github.com/PiratePai/simverse/blob/7228e7505273ae66b99ea66c5fabb94ebfd54a66/tools/distill_ascend_cost_records.py#L21-L44) | 接受率实现消费场景假设，采集尚未接入。蒸馏工具的源文件与哈希登记可作为参考，现有读入范围是局部算子与通信成本。 |

## 运行离线摘要

在仓库根目录运行验收样本。命令向标准输出写入 JSON，输入文件保留原样。

```powershell
python -m simverse.cli trace-summary tests/fixtures/r07b_r09_request_trace.json
```

样本输出完成吞吐 100 token/s、事件吞吐 175 token/s、TTFT P50 4 ms 和 P95 6 ms。TTFT 分位数按最后提交位于观测窗口内的成功请求计算，样本数为 2。单请求 TTFT 和 E2E 另列，无输出的请求标为未知。TTFT 与平均 ITL 的组合 SLO 仅在提供 `slo` 时计算。导入失败返回退出码 2，并在标准错误中报告问题字段。复验命令为 `python -m pytest -q tests/test_request_trace.py tests/test_metrics_v08.py tests/test_resource_core.py`。

## 已实现的 JSON 协议

输入使用 UTF-8 JSON，顶层 `schema_version` 为字符串 `1.0`。纳秒时间戳为本次运行同一单调时钟上的非负 64 位整数。

| 字段 | 类型和约束 |
| --- | --- |
| `manifest` | 对象。包含 `run_id`、`source_kind`、`method` 和 `workload_sha256`。支持 `synthetic` 和 `captured`，方法为 `baseline`、`dflash_v1` 或 `mtp`。 |
| `manifest.workload_sha256` | 用 `simverse.contracts.digest` 对按 `request_id` 排序的数组计算。每项仅含 `request_id`、`sample_id`、`input_tokens`、`arrival_ns`。输出轨迹使用输入文件的完整 SHA256 标识。 |
| 采集清单 | `captured` 须提供 `backend_revision`、`model_revision`、`tokenizer_revision`、`device`、`topology`、`precision`、`command`、`runtime_identity`、正整数 `tp` 与 `ep`，以及 `method_config` 对象。DFlash 与 MTP 还须提供 `method_config.revision`。`raw_files` 是相对路径到完整 `sha256:…` 的映射，导入时逐文件核对。文件位于轨迹所在目录内。 |
| `window` | 对象。包含 `start_ns`、`end_ns`、`clock_id`、`time_basis` 与 `granularity`。时间基准为 `committed` 或 `server_emitted`，提交粒度为 `token` 或 `commit_group`。可选 `warmup_end_ns`、`drain_end_ns` 分别位于窗口起点之前或相等、终点之后或相等。 |
| `requests[]` | 每项包含 `request_id`、`sample_id`、`input_tokens`、`arrival_ns`、`status`、`output_tokens` 和 `emissions`。可选 `admit_ns` 缺省或为 null 时仅检查到达时刻。状态为 `completed`、`cancelled`、`failed` 或 `in_flight`。已结束请求另存 `terminal_ns` 与 `end_reason`。 |
| `emissions[]` | 每项包含 `time_ns` 和非空 `token_indices`。请求内序号自 0 连续，时间允许同刻。逐 token 输入每项只有一个序号。客户端流块须保留在独立采集记录，服务端摘要按本表的观测基准导入。 |
| `slo` | 可选对象。包含 `ttft_max_ns` 和 `mean_itl_max_ns`，阈值取等号。 |
| `rounds[]` | 可选。每项包含 `request_id`、全局唯一的 `round_id`、`configured_k`、`proposed`、`verified`、`accepted`、`committed` 和提交起始序号 `token_start`。导入检查数量上界和提交区间归属。提议数为 0 时另存 `end_reason`。 |
| `batches` 与 `spans[]` | 可选。批 ID 映射到请求 ID 数组。阶段记录提供 `span_id`、`request_id` 或 `batch_id`、`stage`、`role`、`resource`、`timing_boundary` 和 `start_ns`、`end_ns`。时长未知时两端均为 null，并提供 `timing_reason`。可选 `round_id` 须关联同一请求或批内请求。 |
| `stage_attribution` | 可选。按阶段登记资源 span ID 数组。这里登记的 `spans[]` 使用具体资源身份，按需附带 `rank`。`request_wall` 保留请求阶段边界。 |

请求、提交、阶段与轮记录可继承窗口的 `clock_id` 和 `time_basis`。显式登记资源覆盖清单后，资源 span 可以声明自己的本地 `clock_id`。本地时钟上的区间保留在各自的时钟域。原始文件 SHA256 验证内容身份，服务执行和硬件指标仍按采集证据独立验收。

## 采集输入与配对

- baseline、DFlash、MTP 使用同一目标权重与 tokenizer revision、精度、输入 token 序列、请求到达轨迹、采样配置与输出上限。固定设备和 TP/EP、批处理和并发设置、缓存冷暖状态及测量开关。逐方法另记草稿 checkpoint 或 MTP 头、实现和配置的版本。输出长度或停止原因有差异时逐请求披露，按实际提交 token 计数。
- 首轮固定一个后端版本与一个同卡规模，先核对三个方法的实际支持路径、模型输出和可分配预算。缺配对时记录缺项并保留已取得的单方法证据。DFlash DT 仿真与 Ascend 条件成本档各自保留现有身份。Ascend 上机条件见 [A-N6](../ascend-validation-plan.md)。
- 固定请求清单、原始日志、命令、版本和哈希。先预热，再开启观测窗口，排空阶段保留原轨迹。对实际服务比较采用独立进程重复，预先登记 SLO、误差门槛、观察窗口、允许变化的字段和输出一致性判据。记录失败试次与 profiler 开关，必要时以同负载无 profiler 的运行估计采集开销。

## 采集与重放

`simverse collect-service-trace plan.json out-dir` 按 baseline、DFlash、MTP 顺序启动独立的 vLLM 服务端生成进程。三路使用同一份计划、目标模型、tokenizer、BF16、TP/EP、请求 token ID、采样参数和到达调度，关闭前缀缓存。每路先预热并排空，再开始观测。计划时间是发起目标，服务端记录实际到达时刻。超过 `arrival_tolerance_ns` 或运行身份不同会在 `comparison.json` 标为未配对。输出 token ID、结束状态和停止原因分别与 baseline 核对。

每个方法目录包含 `plan.json`、原始 `server.json`、带 SHA256 引用的 `trace.json` 和由现有归约器生成的 `summary.json`。实采还保留 `backend.log`。输出目录须为新目录。进程失败时保留已写入的结果和失败日志。

采集点为 vLLM `AsyncLLM.generate` 在服务端生成进程交付增量输出的时刻，使用 `server_emitted` 和 `commit_group`。同一组内的 token 使用同一观测时戳。engine-core 提供原生事件时，预填充和解码分别记录首次调度至首 token、首 token 至末 token 的请求墙钟区间。

适配器以 [vLLM 11aa1369 的服务端生成入口](https://github.com/vllm-project/vllm/blob/11aa1369e297f67bc4dc26e119d10830f39956c6/vllm/v1/engine/async_llm.py)、[增量输出队列](https://github.com/vllm-project/vllm/blob/11aa1369e297f67bc4dc26e119d10830f39956c6/vllm/v1/engine/output_processor.py) 和 [原生统计字段](https://github.com/vllm-project/vllm/blob/11aa1369e297f67bc4dc26e119d10830f39956c6/vllm/v1/metrics/stats.py) 为准。启动条件为 Linux CUDA、与计划 TP 相同的可见设备数、已登记的空闲显存门槛，以及可导入的固定提交源码安装。固定模型版本和文件身份见 [模型清单](../../assets/identity/required_scenarios_identity.json)。离线验收环境没有 CUDA 设备或 vLLM，实采数据仍待匹配环境。

### 投机轮与服务端输出组

DFlash 与 MTP 在前端注册请求时保留公开请求 ID 与 vLLM 后端请求 ID 的映射。scheduler 记录本轮提议、校验、接受数以及更新前的请求输出偏移，再保留原生停止截断后 `EngineCoreOutput` 实际携带的 token ID。服务端同时记录各 DELTA 组的起始序号和本次已交付 token 总数。[vLLM 请求注册](https://github.com/vllm-project/vllm/blob/11aa1369e297f67bc4dc26e119d10830f39956c6/vllm/v1/engine/async_llm.py#L581-L598) · [vLLM scheduler 输出](https://github.com/vllm-project/vllm/blob/11aa1369e297f67bc4dc26e119d10830f39956c6/vllm/v1/core/sched/scheduler.py#L2354-L2555)

`trace-summary` 按请求 ID 和原生输出偏移核对 token ID，将后端轮关联到从 0 起算的 `token_indices` 与 `emission_group_indices`。一组可以包含多个后端轮，同组仍只有一个服务端观测时戳。普通解码产生的 token 可以与投机轮的 token 同组。`backend_committed` 统计后端输出，`committed` 只统计已交付且通过核对的服务端 token。

`target_bonus` 记录接受前缀后由目标侧提供的 token ID 与服务端输出序号。按原生有效校验计数，全接受时标为 `bonus`，接受前缀短于已校验数量时标为 `replacement`。已证实被截断的目标 token 标为 `not_emitted`，证据不足时标为 `unknown`。[vLLM 拒绝采样与补位](https://github.com/vllm-project/vllm/blob/11aa1369e297f67bc4dc26e119d10830f39956c6/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L1082-L1097)

`round_commits` 保留逐轮结果、已关联轮的 `(proposed, verified, accepted, committed)` 联合分布和逐请求覆盖率。终态原生统计提供预期轮数。缺失后端轮、请求映射或 token 证据时保留缺项原因，后续已有证据的轮继续按原生偏移关联。原生计数冲突、输出序号重叠和 token 不一致会使归约失败。

### 轮内计时与运行时显存

`server.json` 的 `rank_observations` 保留 worker 原始记录。`trace.json` 携带由同一记录生成的 `runtime_observations`，由 `trace-summary` 校验并归约。轮 ID 是本次采集中有调度 token 的后端批次序号，请求归属使用后端原生 ID。同一批次中，`draft` 产生的候选供后续批次校验。

| 阶段 | 计时边界 |
| --- | --- |
| `draft` | 调度候选数大于零时，记录 `speculator.propose` 在当前 CUDA stream 上的区间。 |
| `verify` | 批次含待校验候选时，从 `kv_connector.pre_forward` 入口至 `finish_forward` 入口，包括目标模型 forward 或 CUDA Graph replay。混合批次的区间同时包含同批普通请求的 forward。 |
| `rejection_sampling` | 含候选的批次调用 `rejection_sampler` 的 CUDA stream 区间。边界从拒绝采样器进入到返回，采样前准备 logits 的耗时单独留待观测。 |
| `recovery` | 含候选的批次执行 `postprocess_sampled` 的 CUDA stream 区间，包括提交状态更新和拒绝后修正。 |
| `scheduler_rollback` | 在 engine-core 中以主机单调时钟计时，仅围住 `update_from_output` 内修改 `num_computed_tokens` 和 `num_output_placeholders` 的回退代码块。仅记录实际有待退回 slot 且会更新计数的请求。 |

worker 在阶段所在 stream 上记录 CUDA 事件，排空后读取时长。同一 rank、同一 stream 的 CUDA 时间从首个阶段事件起算，已采区间的 busy 时间取并集。CUDA 阶段的主机时钟标记事件入队和采集窗口。分位数按 rank 计算，某阶段在所有 rank 上完整时才比较 P95。[vLLM 11aa1369 GPUModelRunner 源码](https://github.com/vllm-project/vllm/blob/11aa1369e297f67bc4dc26e119d10830f39956c6/vllm/v1/worker/gpu/model_runner.py) · [PyTorch CUDA Event](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.Event.html)

CPU 回退原始记录位于 `server.json` 的 `scheduler_observations`，按请求和批次归属。适配器在固定版本的单一回退代码块前后插入计时，沿用 vLLM 原有同步或异步调度。CPU 回退使用自己的分位数和区间并集，保持独立于 CUDA stream 和端到端时间。完整窗口内有零次回退时，busy 时间为 0，分位数为空。挂点缺失或样本不完整时，摘要给出原因。[vLLM 11aa1369 scheduler 回退源码](https://github.com/vllm-project/vllm/blob/11aa1369e297f67bc4dc26e119d10830f39956c6/vllm/v1/core/sched/scheduler.py#L2361-L2374)

三路都在预热排空后逐 rank 重置 PyTorch native CUDA allocator 的峰值计数，工作负载排空后读取 `allocated`、`reserved` 的峰值和窗口边界值。vLLM 初始化登记的显存和 KV 预算单列。空闲显存属于前置检查。未分项观测的 KV、workspace、graph 和通信池峰值仍为未知。[vLLM 11aa1369 GPU worker 源码](https://github.com/vllm-project/vllm/blob/11aa1369e297f67bc4dc26e119d10830f39956c6/vllm/v1/worker/gpu_worker.py) · [PyTorch allocated 计数](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.memory.max_memory_allocated.html) · [PyTorch reserved 计数](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.memory.max_memory_reserved.html)

同一窗口前后，worker 用 NVML 按物理 GPU UUID 读取显存用量，并在后台以 20 ms 为目标间隔继续读数。MIG rank 使用父 GPU 的 UUID，同卡数值可能覆盖其他进程和 MIG 实例，不能跨 rank 相加。`device_memory` 记录采样窗口、样本数、实际最大间隔和采样最大值。短于采样间隔的使用峰值可能漏采。实采需单独评估 CUDA 事件、CPU 计时和 NVML 轮询的开销。[NVIDIA NVML 显存查询](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html)

摘要记录每个阶段的预期轮次、已采样本数和缺失轮 ID。缺失 rank、CPU 回退、CUDA 阶段或显存采样会将运行时观测标为不完整，已有样本和服务端吞吐仍可查看。轮归属冲突、越界时戳、allocator 峰值低于边界读数或整卡使用量超过容量会使归约失败。

### 三路阶段对账与比较资格

`trace-summary` 输出 `stage_reconciliation`。请求级覆盖率按适用请求计算，prefill 至少有一个输出 token，decode 至少有两个。投机 CUDA 阶段按 rank 与轮计数，CPU 回退按 scheduler 记录计数。预期数未知或明确为零时，比例留空。各 rank 的本地 CUDA busy 时间和慢 rank 仍在 `runtime_observations` 查看。

重放可在 `server.json` 提供 `stage_attribution` 与 `stage_spans`，批引用通过可选的 `stage_batches` 声明。已归一化到本次服务端窗口坐标的资源 span 使用窗口时钟。仍在设备或 stream 本地域的 span 声明独立 `clock_id`。`trace-summary` 按时钟、rank 与资源归约，并将对齐后的区间裁剪到 `[start,end)` 后取并集。请求级 `request_wall` 区间单列，CUDA 的主机入队时间也不计入资源并集。阶段、资源 span 或时钟对齐任一缺项时，保存可核实的区间和原因，`unattributed_ns` 保持 `null`。

`comparison.json` 将 DFlash 和 MTP 分别与 baseline 对账。`service_metrics_comparable` 核对来源、运行身份、窗口与服务时钟、计划与逐请求配对的到达偏差、输出及停止原因，以及成功请求样本。通过后报告相对 baseline 的吞吐、TTFT 与 goodput 差值。`eligible` 还要求阶段和逐轮输出证据完整、各 rank 的 allocator 和整卡用量及预算可用，并且两路 `unattributed_ns` 都不超过计划登记的 `max_unattributed_ns`。`hardware_eligible` 另要求两路均为硬件采集，且有达到前置显存门槛的记录。合成样本用于验收对账逻辑。真实运行可在实采前登记 `max_unattributed_ns`，缺少门槛时保留各指标与未通过原因。

重放目录缺少某一路的 `server.json` 时，`comparison.json` 在 `missing_modes` 登记缺项，已有方法仍生成摘要。受影响的配对保留未通过原因，另一组配对按已有证据判定。

### Nsight Systems 同钟对账

在满足实采条件的 Linux 主机上，安装可从命令行运行的 Nsight Systems。用同一份计划依次采集三种方法。每个方法目录保存 `profile.nsys-rep`、供重放的 `profile.sqlite` 和 `server.json`。后者记录采集命令、profiler 版本、时钟锚点和各 rank 的预期阶段。重放只需 Python，可从保留原始记录的目录重新生成摘要。

```bash
python -m simverse.cli collect-service-trace plan.json profiled --nsys
python -m simverse.cli collect-service-trace plan.json replayed --replay profiled
python -m simverse.cli trace-summary replayed/baseline/trace.json
```

worker 用 NVTX 范围标记 rank、批次和阶段。固定提交的 vLLM 在 eager forward 和 CUDA Graph 回放前提供逐请求预填充标志。包含待校验候选的批次标为 `verify`，其余批次按原生标志归为 `prefill`、`decode` 或 `mixed_forward`。混合批次保留一个资源区间。投机方法还登记 draft、拒绝采样和 recovery。CPU scheduler 回退使用 engine-core 原始单调时钟记录。[vLLM GPUModelRunner 固定源码](https://github.com/vllm-project/vllm/blob/11aa1369e297f67bc4dc26e119d10830f39956c6/vllm/v1/worker/gpu/model_runner.py)

导入器读取 SQLite 的 `NVTX_EVENTS`、CUDA runtime/driver API 和 kernel、memcpy、memset 活动表。在发起调用的线程上定位完整包含该调用的阶段范围，再用进程身份和 `correlationId` 匹配 GPU 活动。写入资源 span 的是 GPU 实际执行的起止时间，可能晚于 NVTX 范围结束。每个区间保留可回查的原始行，`trace.json` 登记 SQLite 的 SHA256。关联口径核对了 NVIDIA 的 Nsight Systems 2026.6 分析指南（SQLite schema 3.31.4）和官方示例 SQL。离线验收使用按该格式构造的样本。[NVIDIA SQLite 格式与关联示例](https://docs.nvidia.com/nsight-systems/AnalysisGuide/) · [NVIDIA CLI 与 CUDA Graph 采集](https://docs.nvidia.com/nsight-systems/UserGuide/)

服务进程在观测前后各发出一个带本次采集 ID 的 NVTX 点标记，并在每次调用前后读取主机单调时钟。两组记录共同限定报告时钟到服务窗口的偏移。`manifest.nsys_import.clock` 记录锚点、偏移估计和纳秒误差界。缺少可用锚点时，GPU 区间仍可按报告时钟归约。阶段清单、NVTX 标记或对应 GPU 活动缺失时，可在 `manifest.nsys_import` 和 `stage_reconciliation.attribution` 查看原因，整窗残差保持未知。

复验命令为 `python -m pytest -q tests/test_service_trace.py -k nsys`。三路合成样本中，GPU 在发起调用后异步执行。对齐后裁剪到 40 ms 观测窗，区间并集为 25 ms，未归属时长为 15 ms，完成请求吞吐为 100 token/s。真实部署的阶段残差和 profiler 开销仍须在匹配硬件上复验。

### Nsight 开关配对与开销

默认每种方法按「关闭、开启」顺序在两个独立的服务进程中运行同一份计划，一轮共六个试次。两侧保留该方法原有的预热、轮内计时和显存采集。开启侧额外启用 Nsight 的 CUDA/NVTX 跟踪、阶段标记与时钟锚点。记录的吞吐和 TTFT 反映服务窗口内开启这套采集的影响，SQLite 导出发生在服务进程退出后。[NVIDIA CUDA Graph 跟踪与运行开销](https://docs.nvidia.com/nsight-systems/UserGuide/)

```bash
python -m simverse.cli collect-service-trace plan.json paired --nsys-pair
python -m simverse.cli collect-service-trace plan.json replayed --nsys-pair --replay paired
python -m simverse.cli trace-summary replayed/on/dflash_v1/trace.json
```

每次运行使用新目录。`off/<方法>/` 和 `on/<方法>/` 分别保留原始记录、轨迹和摘要。顶层 `profiler_overhead.json` 按方法列出两侧轨迹路径、SHA256、采集来源、开关证据和配对结果。重放重新读取原始服务记录和 SQLite，复用 `trace-summary` 的归约结果。新采集在 `server.json` 写入 `nsys_enabled`。旧版关闭侧实采记录可用原始 worker 命令识别。开启侧由本次采集绑定的 SQLite 哈希或匹配的 NVTX 锚点识别，整窗阶段残差可独立保持未知。

配对核对计划、模型与投机配置、来源、设备和运行时、预热次数、服务时钟和观测窗。每个请求的输入、实际到达偏差、输出 token、终止状态和停止原因也须通过核对。开启侧独有的 `runtime.nsys` 保存 profiler 版本和参数。采集或校验失败时，`missing` 记录对应试次，其他方法继续执行。有记录但配对条件不满足时，`checks` 说明原因，单侧指标仍可查看。实采命令写出报告后，只要有方法未配对就返回退出码 2。

| 指标 | 原单位差值 `delta` | 相对开销 `overhead_percent` |
| --- | --- | --- |
| 窗口内完成请求吞吐、提交事件吞吐（token/s） | 开启值 − 关闭值 | (关闭值 − 开启值) / 关闭值 × 100 |
| 服务端 TTFT P50、P95（ms） | 开启值 − 关闭值 | (开启值 − 关闭值) / 关闭值 × 100 |

正开销表示吞吐下降或 TTFT 增长。关闭值为零时只保留原单位差值。某侧缺失 TTFT 样本时，两项 TTFT 差值保持未知，可用吞吐继续比较。`sample_counts` 给出两侧各自窗口内成功完成的请求数。请求跨窗会改变 TTFT 分位数的样本组成。相对变化以对照值为分母的口径参考了 Google Benchmark v1.9.4 的源码和回归样本。[比较实现](https://github.com/google/benchmark/blob/eddb0241389718a23a42db6af5f0164b6e0139af/tools/gbench/report.py#L80-L88) · [测试样本](https://github.com/google/benchmark/blob/eddb0241389718a23a42db6af5f0164b6e0139af/tools/gbench/report.py#L457-L478)

离线验收复用 A–E 的成组提交轨迹。将 B 的末组移到右边界 50 ms、C 的唯一提交移到 20 ms 后，成功完成的样本从 B、C 变为仅 C。baseline 关闭和开启侧的完成吞吐分别为 100 和 25 token/s，提交事件吞吐为 125 和 75 token/s，TTFT P50 为 4 和 8 ms，P95 为 6 和 8 ms。DFlash 将两组时序互换以验证负开销，MTP 两侧相同以验证零开销。复验命令为 `python -m pytest -q tests/test_service_trace.py -k nsys_pair`。

### 多轮独立重复

`--repetitions N` 指定每种方法的配对轮数。以下命令在匹配硬件上启动 18 个独立服务进程，每个进程执行相同的计划和预热。每轮依次运行 baseline、DFlash、MTP，每种方法在奇数轮先关闭后开启 Nsight，偶数轮先开启后关闭。这样每两轮内两侧各先运行一次。独立进程与交错测量的设计参考了 pyperf 2.11.0 和 Google Benchmark v1.9.4。[pyperf 进程启动](https://github.com/psf/pyperf/blob/bb4d86e667d207d3236765a4009e7c11dd428508/pyperf/_manager.py#L86-L109) · [Google Benchmark 轮次编排](https://github.com/google/benchmark/blob/eddb0241389718a23a42db6af5f0164b6e0139af/src/benchmark.cc#L465-L485)

```bash
python -m simverse.cli collect-service-trace plan.json series --nsys-pair --repetitions 3
python -m simverse.cli collect-service-trace series/plan.json replayed --nsys-pair --replay series
```

`profiler_schedule.json` 登记计划 SHA256、采集系列 ID 和预定轮数。每侧原始记录在 `repeat-001/{off,on}/<方法>/` 等目录中保存轮次、执行位置与独立试次 ID。重放读取原始记录及开启侧 SQLite，校验开关状态、执行位置和 ID。缺少一侧时，该轮保留可用侧的指标和缺失原因。整轮缺失仍计入预定轮数。重复占用有效位置的试次 ID 或开启侧采集 ID 会使涉及的配对失效。

`profiler_overhead.json` 的 `rounds` 保留每轮的开关顺序、轨迹、窗口样本数和带符号差值。`aggregate` 按方法报告预定配对数、有效配对数和具备硬件比较资格的配对数。同一方法跨轮汇总要求采集系列、来源、运行时及 profiler 配置、窗口、预热和请求输出一致。每项指标分别统计原单位差值和相对开销的有效数。每个有效配对权重相同，TTFT P50/P95 先由各试次的 `trace-summary` 归约，再计算轮内开销。

波动采用中位绝对偏差（MAD），即各轮开销与开销中位数之差的绝对值的中位数。吞吐差值用 token/s，TTFT 差值用 ms，相对开销的 MAD 用百分点。一个有效值可以给出中位数，MAD 保持未知。零个有效值时两者均为未知，并附原因。[pyperf 的 MAD 实现](https://github.com/psf/pyperf/blob/bb4d86e667d207d3236765a4009e7c11dd428508/pyperf/_utils.py#L383-L388)

三轮离线样本复用上文的请求 B、C，按每轮各侧的半开窗口分别归约。baseline 的完成吞吐开销为 +75%、0%、−300%，中位数为 0%，MAD 为 75 个百分点。TTFT P50 和 P95 开销的中位数均为 0%，MAD 分别为 50 和 25 个百分点。DFlash 的第 2、3 轮各缺相反的一侧，有效配对数为 1。MTP 有 3 个完整配对，其中一轮关闭侧的完成吞吐为零，完成吞吐相对开销只有 2 个有效值，中位数为 37.5%，MAD 为 37.5 个百分点。复验命令为 `python -m pytest -q tests/test_service_trace.py -k nsys_repetitions`。

### 先开与先关的开销比较

运行上面的多轮采集或重放命令后，查看 `profiler_overhead.json` 的 `aggregate.<方法>.by_order`。`on_first` 表示先开 Nsight，`off_first` 表示先关。预定配对数按轮次的执行顺序计数，有效配对须通过两侧原始记录的执行位置和身份校验。每组分别给出完成请求吞吐、提交事件吞吐、TTFT P50 和 P95 的开销中位数、MAD 和有效配对数。两组沿用相同的轮内公式，每轮均以关闭侧为参考。按记录的配置分组并在参考组有数据时比较的做法参考了 Go benchstat 的实现。[分组实现](https://github.com/golang/perf/blob/4febdb082b2ce2a0f9f6f496698aa5a2273279b8/cmd/benchstat/internal/benchtab/builder.go#L79-L103) · [参考组匹配](https://github.com/golang/perf/blob/4febdb082b2ce2a0f9f6f496698aa5a2273279b8/cmd/benchstat/internal/benchtab/builder.go#L192-L205)

`order_comparison.<指标>.<字段>.on_first_minus_off_first` 等于先开组中位数减先关组中位数。`overhead_percent` 的组间差值用百分点，`delta` 的组间差值沿用 token/s 或 ms。两组有效配对数可以不同。`opposite_sign` 为真表示两个中位数一正一负，任一为零时为假。任一组缺少该指标的有效值，或两组运行身份不一致时，组间差值和符号判断均为 `null`，`reason` 给出原因。组内身份一致的统计仍可查看。顺序差值描述这批试次中观测到的差异。

三轮离线样本中，baseline 的第 1 轮开启后变慢，第 2 轮开启后变快，第 3 轮两侧相同。先关组有 2 个有效配对，先开组有 1 个。手算相对开销如下。

| baseline 指标 | 先关组中位数 | 先开组中位数 | 先开减先关（百分点） |
| --- | ---: | ---: | ---: |
| 完成请求吞吐 | +37.5% | −300% | −337.5 |
| 提交事件吞吐 | +20% | −66.67% | −86.67 |
| 服务端 TTFT P50 | +50% | −50% | −100 |
| 服务端 TTFT P95 | +16.67% | −25% | −41.67 |

DFlash 移除先开组唯一一轮，两组分别保留先关 2/2、先开 0/1，组间差值未知。MTP 的先开组仍有 1 个完整配对，但关闭侧的完成吞吐为零，且窗口内缺少 TTFT 样本。该组的完成吞吐相对开销和 TTFT 开销均无有效值，完成吞吐原单位差值仍可比较，先开减先关为 +100 token/s。复验命令为 `python -m pytest -q tests/test_service_trace.py -k nsys_repetitions`。

### 实采计划示例

按实际设备预算、拓扑、版本和预注册负载替换示例值，再运行采集。时间字段均为纳秒。每项请求提供已经由固定 tokenizer 生成的输入 token ID，示例 token 仅用于展示格式。 `warmup_runs` 和 `warmup_timeout_ns` 可省略，默认 1 次和 300 秒。

```json
{
  "schema_version": "1.0",
  "run_id": "qwen36-r07b-r09",
  "model_revision": "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
  "tokenizer_revision": "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
  "draft_revision": "f181eece646affea2c38b2765f1aaa01a9734ccd",
  "runtime_identity": "填写驱动与运行环境身份",
  "topology": "填写实际设备与互联拓扑",
  "tp": 2,
  "enable_expert_parallel": false,
  "minimum_device_memory_bytes": 64424509440,
  "gpu_memory_utilization": 0.9,
  "max_model_len": 4096,
  "max_num_seqs": 8,
  "dflash_k": 15,
  "mtp_k": 1,
  "arrival_tolerance_ns": 2000000,
  "sampling": {"temperature": 0, "seed": 1, "max_tokens": 64, "ignore_eos": false},
  "window": {"start_ns": 0, "end_ns": 10000000000, "drain_end_ns": 20000000000},
  "requests": [
    {"request_id": "r1", "sample_id": "prompt-1", "prompt_token_ids": [9707], "planned_arrival_ns": 100000000},
    {"request_id": "r2", "sample_id": "prompt-2", "prompt_token_ids": [14924], "planned_arrival_ns": 200000000}
  ]
}
```

```powershell
python -m simverse.cli collect-service-trace plan.json run-out
python -m simverse.cli trace-summary run-out/dflash_v1/trace.json
python -m simverse.cli collect-service-trace plan.json replay-out --replay run-out
```

可用 `python -m pytest -q tests/test_service_trace.py` 复验三路离线样本。测试复用 A–E 请求、同刻输出和半开窗口，核对每路完成吞吐 100 token/s、事件吞吐 175 token/s、TTFT P50 4 ms 和 P95 6 ms。双 rank 合成样本核对 rank 0 拒绝采样 P95 为 3 ms，CPU 回退 P95 为 5 μs，整卡采样峰值分别为 780 B 和 880 B，并验证 allocator 数据、区间并集、零次回退及缺项。原生投机分布、计划不匹配、到达偏差和输出差异分别有断言。

轮次关联样本使用下文的 DFlash 三轮和 MTP 两轮手算数据，覆盖同组多轮、重复 token、全接受 bonus、拒绝补位、输出上限截断和后端轮缺失。轮缺失时，后续轮的输出序号保持原位。该样本三路完成吞吐同为 100 token/s。

## 最小输入字段

以下为完整采集目标。实际设备、容量和硬件阶段证据按采集计划归档。请求轨迹使用距本次采集起点的整数纳秒，轮内 CUDA 事件使用各 rank 和 stream 的相对时间。展示时转换为毫秒。缺失值使用 `null` 和原因。跨进程或跨设备的时钟仅在对齐依据与误差可追溯时计算差值。

| 对象 | 必采字段 |
| --- | --- |
| 运行清单 | schema 版本、`source_kind`（合成或采集）、`run_id`、方法、后端与改动身份、权重和 tokenizer revision、设备与拓扑、TP/EP、精度、方法配置、请求清单哈希、采集命令和原始文件哈希。 |
| 观测窗口 | 窗口起止、预热与排空边界、单调时钟来源、时间基准、流粒度（逐 token 或成组提交）。客户端轨迹如有采集，另记同名字段和自己的时钟。 |
| 请求与提交 | 请求 ID、输入 token 数与样本身份、arrival、admit、提交输出序号和时刻、输出 token 数、完成状态、终止时刻与原因。多 token 组保留序号范围和组提交时刻。客户端只有流块时记录块粒度。 |
| 服务阶段 | span ID、请求或批 ID、轮 ID、角色、设备/rank、资源、阶段、起止、计时边界及可定位的原始记录引用。baseline 采 prefill/decode。DFlash 与 MTP 分别采 draft、verify、commit/recovery 和实际存在的附加阶段。 |
| 投机轮 | 请求 ID、轮 ID、配置上限、实际提议数、实际校验数、接受草稿前缀长度、提交 token 数及结束原因。可识别时单列 target bonus 和其输出序号。记录 `K=0` 的原因并单列。 |
| 容量 | 每 rank 可分配预算、观测峰值、采样窗口和口径。保留 allocated/reserved 及 KV、workspace、graph、通信池等可定位分量，缺值单列。 |

校验包括唯一 ID、引用闭合、输出序号连续、时间单调、窗口正长度、请求到达与输出顺序，以及每轮 `0 ≤ accepted ≤ verified ≤ proposed ≤ configured_k`。提交 token 数按停止和截断后的实际事件核对。EOS 或输出上限可能改变本轮提交数量。按请求保留 `(proposed, verified, accepted, committed)` 的联合记录，另报接受长度直方图、样本数和条件分布。有明确分母时才给全接受比例。只拿到均值或边际分布时，动态 K 的联合律保持未知。

## 指标和残差

| 指标 | 首轮验收口径 |
| --- | --- |
| TTFT / E2E | 服务端首个提交输出减 arrival，最后提交输出减 arrival。终止时刻另留作请求状态核对。全程无输出保持未知。 |
| ITL / 请求 TPOT | 同请求同时间基准下报告相邻输出的间隔分布。另报请求平均间隔 `(last - first) / (N - 1)`。只有 0 或 1 个 token 时返回 `null`。对于可证实的同刻提交，保留零间隔。只有流块且无法确认组内提交时，报告块间隔和粒度。 |
| 吞吐 | 用窗口 `[start,end)` 内的提交 token 数除墙钟，单位 token/s。完成请求口径另列，以成功请求的最后提交落入窗口为归属条件。带输出的失败或取消请求实际提交仍计入事件吞吐，状态和计数单列。 |
| Goodput | 只计在窗口内成功完成且同时满足预先冻结的 TTFT 和请求平均 ITL 阈值的请求，分别报告 req/s 和 token/s。单 token 请求仅检查 TTFT。缺失的必需观测不能通过 SLO。 |
| 分位与残差 | 保留样本量和分位估计方法。阶段对账先按已对齐的同边界区间取并集，报告对应墙钟和未解释残差。对照仿真时另报同边界的有符号误差和绝对误差。时钟不可对齐或阶段缺失时保留未知。 |

同 rank/资源的 busy 时间用区间并集。在多 rank 或有重叠的运行中分别披露慢 rank、每 rank 资源窗口和端到端墙钟。只在资源归属和时钟都成立时给联合窗口。显存缺口和未归属时长继续进入证据门禁，按 [合入准则](../MERGE_CRITERIA.md) 判定。

## 离线验收样本

时间均为毫秒。观测窗口为 `[10,50)`。A 的两个 `20` 是明确记录的同刻服务端提交。

| 请求 | 到达 | 提交时刻 | 状态 |
| --- | ---: | --- | --- |
| A | 0 | 8、20、20、50 | 成功 |
| B | 4 | 10、30、48 | 成功 |
| C | 12 | 16 | 成功 |
| D | 41 | 45 | 49 时取消 |
| E | 42 | 无 | 43 时失败 |

- 窗口内有 7 个提交 token，事件吞吐为 175 token/s。A 最后提交在右边界，按完成口径只有 B、C 的 4 token，完成吞吐为 100 token/s。
- 修复前，非空输出列表会跳过最后提交的窗口检查，使完成吞吐误计为 200 token/s。V08 回归现在断言完成吞吐为 100 token/s、完成请求数为 2，并核对左边界计入和事件吞吐。
- B 的 TTFT 为 6 ms，E2E 为 44 ms，ITL 为 20、18 ms，请求平均间隔为 19 ms。C 的 TTFT 为 4 ms，平均间隔为 `null`。示例 SLO 取 TTFT ≤ 5 ms、请求平均间隔 ≤ 20 ms，只有 C 通过，goodput 为 25 req/s 和 25 token/s。E 的 TTFT 为 `null`。
- 投机另设手算样本。DFlash 的 `(proposed, verified, accepted, committed)` 可取 `(3,3,0,1)`、`(3,3,3,4)` 及输出上限截断的 `(2,2,1,1)`，接受长度直方图的 0、1、3 档各有 1 轮。MTP 用独立的 `(1,1,0,1)`、`(1,1,1,2)`。baseline 没有投机轮。
- 残差样本以 `[10,50)` 为墙钟，资源区间裁剪后的并集由 `[10,20)`、`[18,25)` 和 `[40,50)` 得到。三路均得到 25 ms 已归属和 15 ms 未归属。另一时钟的资源区间只保留本地 busy。丢失区间或运行时阶段时，未归属时长均为未知。15 ms 门槛允许合成样本通过离线对账，收紧到 15 ms 减 1 ns 后两组配对均未通过。
- 负例至少覆盖逆序时间、重复输出、缺失轮引用、接受数超过校验数、混用时钟、采集身份不匹配，以及模拟合成数据被标记为硬件实测。

从仓库根目录运行下列命令，预期输出为 100.0 token/s。

```powershell
py -3.12 -c "from simverse.execute.reduce import throughput_tokens_per_ms as t; e = {'A':[8,20,20,50],'B':[10,30,48],'C':[16],'D':[45],'E':[]}; print(t(e, ['A','B','C'], 10, 50, 'completed_requests') * 1000)"
```

实施验收按三个阶段进行。先以人工样本完成导入拒错和手算对账。再由匹配环境采三路服务证据，逐请求核对配对、停止与采数覆盖。最后用真实数据验收事先登记的延迟、吞吐、显存和残差门槛。当前交付已验收三路重放、阶段覆盖率、交叠区间、跨时钟隔离、缺项和比较资格。匹配硬件采集及其阶段残差仍待验收。

## 上游参考

- 阅读了活跃的 vLLM 仓库在 `11aa1369` 的服务基准归约及模拟流测试。借鉴成功请求筛选、区分服务端与客户端时间、剔除无内容流块和覆盖单 token 边界。本仓保留半开窗口、实际提交序号和显式缺值，避免将客户端分块统计直接当作服务端逐 token 指标。所查代码与测试为源码阅读。 [基准源码](https://github.com/vllm-project/vllm/blob/11aa1369e297f67bc4dc26e119d10830f39956c6/vllm/benchmarks/serve.py) · [时序测试](https://github.com/vllm-project/vllm/blob/11aa1369e297f67bc4dc26e119d10830f39956c6/tests/benchmarks/test_endpoint_request_func_timing.py)
- vLLM 官方说明区分提议数、校验数和接受数，部分版本可导出逐轮列表。按实际采集版本核查字段，再与服务端提交事件对账。现有 DFlash 双栈核对和 MTP 头映射仍分别作为实现证据。 [接受统计](https://docs.vllm.ai/en/latest/features/speculative_decoding/acceptance_metrics/) · [DFlash 服务栈审查](dflash-serving-audit-20261112.md) · [MTP forward 映射](qwen36-mtp-forward-20261113.md)
- 参考了 Perfetto v52.0（`52dc460c`）的时钟快照转换源码及测试。转换依赖有记录的时钟关系。本仓消费已归一化的资源区间，原始异钟区间保留在本地域，用现有 `busy_integral` 归约重叠。所查源码与测试为源码阅读。[Perfetto 时钟源码](https://github.com/google/perfetto/blob/52dc460cd7840c4b948d6151fe9a60dfc583df35/src/trace_processor/importers/common/clock_tracker.cc) · [时钟测试](https://github.com/google/perfetto/blob/52dc460cd7840c4b948d6151fe9a60dfc583df35/src/trace_processor/importers/common/clock_tracker_unittest.cc)
