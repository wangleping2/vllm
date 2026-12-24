# LWD 边云视频输入

范围：Qwen3.6 / Qwen3.8（`Qwen3_5ForConditionalGeneration`）与 GLM-5.3-Flash
（`Glm5NextForConditionalGeneration`）。Qwen3.8-Flash-Next
（`Qwen4ExpForConditionalGeneration`）不在范围。

## 链路改了什么

| 位置 | 改动 |
| --- | --- |
| `lwd_comm/lwd_prefix.py` | 媒体哈希链 `_MODALITY_IDS` 增加 `video: 2`（`image: 1` 不变，wire 向后兼容） |
| `control_edge_scheduler/lwd_edge_probe.py` | probe 的媒体项收录 image + video（排除 `prompt_embeds`） |
| `control_edge_scheduler/lwd_edge_scheduler.py` | 白名单放行 `video`；EVS 剪枝仍拒绝 |
| `lwd_comm/lwd_mm_identity.py` | 指纹覆盖视频处理器类/配置与解码库（`MM_ABI_VERSION` 不变） |
| `worker/lwd_edge/lwd_edge_mm_cache.py` | 视频逐条编码；图片按 vision token 预算分批（预算 = `scheduler_config.max_num_encoder_input_tokens`）；编码缓存按字节预算（1 GiB），存活请求引用的条目不淘汰 |
| `control_edge_scheduler/lwd_edge_scheduler.py` | 云侧预留前缀上报为 `prefill_stats`，客户端 `cached_tokens` 反映真实命中 |

## 部署须知

### 启动参数

- `--limit-mm-per-prompt`：video 是**视频个数**，不是帧数。
- `--media-io-kwargs '{"video": {"fps": 2, "max_frames": 8}}'`：建议配兜底。不配时
  裸 `video_url` 客户端会用 loader 默认（Qwen3-VL 是 `fps=2`、`max_frames=768`），
  容易撞解码预算。
- `--trust-request-mm-kwargs`：请求级 `media_io_kwargs` / `mm_processor_kwargs`
  默认被拒，要用请求级覆盖必须开。
- `--video-pruning-rate`：LWD 下仍被拒绝（见"已知限制"）。

### loader 语义（最容易踩）

Qwen3.6/3.8 走 `Qwen3VLVideoBackend`，GLM-5.3-Flash 走 `Glm5NextVideoBackend`：

- **`num_frames` 无效**。帧数 = `clamp(时长 × fps, min_frames, max_frames)`，且不超过
  视频总帧数；采样是全片均匀 linspace，不是取前 N 帧。
- **`max_pixels` 是整段视频的预算**，每帧像素 ≈ `max_pixels / 帧数`。所以帧数翻倍而
  `max_pixels` 不变时，token 数基本不变。
- GLM 额外约束：视觉 token 硬上限 `_MAX_VIDEO_TOKENS = 30000`；fps 元数据必须有效，
  否则 `raise ValueError`；帧间会插入 `"{t} seconds"` 文本 token。

### 预算

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` | 683 MiB | 按**解码后帧字节**计，同请求多视频**累加** |
| `VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB` | 256 | http 下载体积 |
| `VLLM_VIDEO_FETCH_TIMEOUT` | 30 | 视频拉取超时（秒） |

边侧 encoder 输出缓存的预算是**硬编码**的 `LWD_MM_HASH_CACHE_MAX_BYTES = 1 GiB`
（`lwd_edge_mm_cache.py`），不是环境变量、不可配；存活请求引用的条目不淘汰。

每个视觉 token 的字节数按模型 config 定量（`vision_token_bytes`：
`out_hidden_size × (1 + deepstack 层数) × dtype`；Qwen3-VL 系把 deepstack 特征拼在
输出上，GLM 不拼），启动时打一条 `encoder cache budget ... = N vision tokens`。
请求进入前由 engine 的 `_lwd_mm_budget_reason`（`lwd_edge_engine.py`，与 `_lwd_gate_reason`
并列）按"本请求 + 已提交集合"估算，放不下就以 `mm_budget_exceeded` 拒绝（可重试）。
已提交集合 = 仍处于 PREFILL 的请求 + 已过检、等 prefix READY 才入队的请求
（它们还不在 `scheduler.requests` 里，不计入就会被漏掉）。

两条口径说明：

- **不看缓存状态**：engine 看不到 worker 的 `_hash_embeds`，所以重复请求同一媒体、
  两个请求共享同一 identifier 都按全价计（共享的还会各自算一次），可能拒掉本可命中
  缓存的请求。这是保守取舍，不是精确记账。
- **已提交集合含队列里的批**：`batch_queue`（深度 3）里已派发、未执行完的 EMBED 批，其
  请求在 scheduler 看来已过 PREFILL，但 worker 还没执行到释放它条目的那个 chunk，准入会
  把它们一并计入（早先版本漏计，实测出现过 17 条 1.027 GiB 的超预算告警）。剩余窗口只有
  按 config 估算的 `bytes/token` 误差，以及"请求已结束但 `release_finished` 还没跑"的极短
  窗口；真出现时 worker 仍打 `over budget with only live entries` 告警，条目随后变非存活
  即被淘汰回预算内。

### ABI 一致性（破坏性）

- 指纹输入新增视频处理器配置与解码库版本（它们决定一段视频产生多少占位符），
  **边云必须跑同一版本**，否则指纹不同、多模态请求被拒。
- `limit_per_prompt` / `media_io_kwargs` / `mm_processor_kwargs` /
  `video_pruning_rate` 都在指纹里，**两边必须完全一致**，否则所有多模态请求被拒。
- `MM_ABI_VERSION` 仍为 `mm1`（未发布，无兼容负担）；版本串仍由
  `validate_mm_abi_header` 独立校验。

### 前缀命中与 cached 口径

- 命中数是 LWD 哈希块大小的整数倍（本部署 `hash_block_size=896`）；
  **prompt 短于一个块不可能命中**（例如 774 token 的请求恒为 0）。
- 视频的媒体覆盖块可以命中并复用；命中后边侧只 embed 尾部窗口，continued prefill
  仍用权威 embedding。
- 客户端 `prompt_tokens_details.cached_tokens` 由边侧记录的云侧预留前缀上报
  （`prefill_stats`，只报一次，且只在请求的**首个输出**上被消费）。
- probe 命中的请求走 speculative 准入（不等 READY）：入队时先按 probe hit 记录，
  READY 早于首个输出时用云侧权威 `hit_tokens` 覆盖；READY 晚到则只告警、报不上
  （`output_processor` 只在首个输出读 `prefill_stats`）。

## 已知限制

- **EVS（`--video-pruning-rate`）不支持**：边侧缺剪枝后的 M-RoPE 重算；GLM 本身也没有
  剪枝实现（只有 `is_multimodal_pruning_enabled` 标志），打开只会关掉 encoder CUDA
  graph 而不省 token。LWD 侧显式拒绝。
- **边侧 encoder 只有拒绝、没有背压**：每次 forward 的 vision token 有上限（`max_num_encoder_input_tokens`），超预算的单条目单独编码并告警；字节预算放不下时**直接拒绝请求**（`mm_budget_exceeded`），不排队也不推迟，多视频并发时峰值仍靠逐条编码兜底。编码缓存按字节淘汰时**不会动存活请求引用的条目**（淘汰它们会让 `encoder_outputs` 抛错打死引擎）；剩余窗口（`bytes/token` 估算误差、请求已结束但 `release_finished` 未跑）仍可能小幅超预算并告警（见"预算"小节），此时只能靠降并发或降帧数缓解。
- **audio / audio-in-video 不支持**：三个模型都没有 audio 分支。
- **`gather_chunk` 长度守卫是存量静默返回**：`prompt_offsets` 与 `req_ids` 不齐时会返回
  空的多模态行（占位符被当文本 embedding），现在只打 ERROR 日志，未改行为。

## 可观测性

探针是 DEBUG（`VLLM_LWD_LOG_LEVEL=debug` 打开），守卫告警是 ERROR：

```text
[Lwd][perf] mm-gather-enter reqs=1 new_reqs=1 registered_feats=1
[Lwd][perf] mm-gather       reqs=1 offsets=1 registered_reqs=1
[Lwd][perf] mm-encoder      reqs=1 items=1 dur=928.47ms
[Lwd][perf] mm-encoder      reqs=1 items=0 (all cached)
[Lwd][perf] mm-merge        items=1 is_mm_rows=8095
[LWD] embed batch prompt_offsets=0 != req_ids=1 (reqs=[...]); multimodal
      placeholders would be embedded as text
```

判读：

- `items=N` 未命中、编码了 N 个（同一 identifier 只算一次）；`items=0 (all cached)` 命中边侧编码缓存。
- `is_mm_rows=N` 是**当前 chunk 窗口**内的多模态行（窗口与 mm span 不相交时合法为 0）。
- `offsets != reqs` 伴随 ERROR，说明长度守卫触发。

## 验证记录（Qwen3.6-27B，边云 LWD）

| 项 | 结果 |
| --- | --- |
| 视频媒体块前缀命中 | `hit_tokens=2688`（3 × 896），重复请求 `cached=2688` |
| 跨 chunk 长视频 | 14246 token，两段 `is_mm_rows=8095 + 5985`；编码只做一次 |
| 双 clip 多视频 | `registered_feats=2`，一条新编码 + 一条命中缓存，`mm-merge items=2` |
| 缓存按参数隔离 | 换 `max_pixels`、换 `max_frames` 均重新编码且不命中 |
| 占位符未被当文本 | 全程 `is_mm_rows>0`，无守卫 ERROR |

## 验证记录（GLM-5.3-Flash，边云 LWD）

| 项 | 结果 |
| --- | --- |
| 单视频端到端（8 帧） | `registered_feats=1`、`mm-encoder items=1`、`mm-merge items=1 is_mm_rows=4784`，prompt 4827 |
| 同参重复 | `mm-encoder items=0 (all cached)`，`is_mm_rows=4784` 与首次一致 |
| 缓存按参数隔离 | 换 `max_frames`（12 帧 → `is_mm_rows=7176`）、换 `max_pixels` 均重新编码且不命中 |
| 跨 chunk 长视频（C=8192） | 16/24/32 帧 `sum_rows` = 9568/14352/19136，与 `above the per-forward budget` 告警里的 `needs=` 一致；pad 9000 时首 chunk `is_mm_rows=0`（纯文本路径）；32 帧三段 8139/8150/2847 |
| 占位符未被当文本 | 全程无 `embedded as text`、无守卫 ERROR |
| 单视频上限 | 模型硬上限 1：`--limit-mm-per-prompt '{"video":2}'` 仍返回 `At most 1 video(s)` |
| 前缀命中 | 边侧 `hash_block_size=640 alignment=640(required=True)`；重复请求 probe 命中 4480（7×640），走 speculative 准入 |
