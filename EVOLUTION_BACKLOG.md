# Veora Evolution Backlog

高杠杆进化提案池（按 3:1 进化/剪枝机制推进，每轮认领 1 项并标记已消费）。

- [x] **[Mode 1] 自动破音巡检与手术级局部精修引擎** (`veora-dsp::qc` + `veora-core::patch` + CLI `inspect-qc`/`patch` + Tauri) — Round 1 (`5c727a6`)
- [x] **[Mode 2] 人工批量喂料声纹提纯与数据集炼丹前置管道** (`veora-dsp::purity` + `veora-core::dataset` + CLI `curate` + Tauri) — Round 2 (`d7c2372`)
- [x] **[Mode 3] 一句话全自动 AI 寻声瀑布流引擎与角色资产库** (`veora-core::hunter` + CLI `hunt` + Tauri `hunt_voice_for_prompt`/`list_character_assets`/`register_character_asset`) — Round 3
- [x] **[Red-Team / Prune] Round 4 红队压测与瘦身剪枝轮**：清理 `veora-core` 未使用依赖 `tracing` 警告、音频管线 RTF/内存拷贝热路径审计、核查全链路静默降级告警与跨平台边界单测加固。 — Round 4
- [x] **[Desktop UI] 三态工作站统一入口与波形破音标红面板**：在 `apps/desktop` 接入已有音模（破音标红+局部重绘）、人工批量喂料提纯、AI 一句话寻声三态视图。 — Round 5
- [x] **[Neural Bridge] 原生高保真神经翻唱后端桥接（BS-RoFormer + RMVPE + RVC v2 / Seed-VC）**：在不破坏纯 Rust 客户端轻量化前提下，提供统一可插拔的录音棚级神经推理节点接入协议（`veora-core::neural_bridge` + CLI `veora node` + Tauri `get_neural_bridge_status`/`configure_neural_bridge`）。 — Round 6
- [x] **[DAG Neural Dispatch] 管线直连神经节点调度与桌面端节点状态面板**：将 `PipelineOrchestrator`（分离/翻唱阶段）与 `ThreeModeStudioDrawer` 接入 `NeuralBridge`，支持 `StrictStudio` 硬阻断与 `AllowPreviewWithWarning` 显式降级切换。 — Round 7
- [x] **[Red-Team / Prune] Round 8 红队压测与瘦身剪枝轮**：神经桥接超时/大包/chunked 边界压测、全链路 RTF 与内存占用复测、死代码与静默降级零容忍巡检。 — Round 8
- [x] **[Mode 2/3 Training Bridge] 远程 GPU 节点一键自训协议（`/v1/train`）与训练进度流式回报**：打通 `curate` 提纯数据集与远端 RVC v2 48k 训练任务提交、轮询及成品 `.pth`/`.index` 自动入库 `CharacterAssetVault`。 — Round 9
- [x] **[Mode 1 Surgical Neural Patch] 破音局部精修直连神经节点重绘**：在 `surgical_patch_vocal_buffer` 支持通过 `NeuralBridge`（`/v1/convert`）仅对破音 ±1.5s 窗口执行录音棚级 RVC v2 / Seed-VC 局部重绘并 Hann 交叉淡入淡出无缝拼接，窗口外逐比特零损伤。 — Round 10
- [x] **[Mode 3 Autonomous Runner] AI 一句话寻声端到端编排执行器**：在 `veora-core::hunter` 新增可执行的闭环调度器，按 L1 命中直连翻唱 / L2 零样本 Seed-VC 秒出试听 / L3 寻声→提纯→`/v1/train`→自动入库→翻唱全自动推进。 — Round 11
- [x] **[Red-Team / Prune] Round 12 红队压测与瘦身剪枝轮**：覆盖训练轮询状态机、局部神经重绘窗口对齐精度、全链路 RTF/内存复测与死代码零容忍审计。 — Round 12
- [x] **[Neural Worker Reference] 录音棚级 GPU 神经推理节点标准实现（BS-RoFormer + RMVPE + RVC v2 48k / Seed-VC + `/v1/train`）**：在 `services/neural-node` 提供与 `veora-core::neural_bridge` 100% 协议对齐的可部署 GPU 推理/训练节点服务与健康探针测试，确保零配置对接 Veora 纯 Rust 客户端。 — Round 13
- [x] **[Mode 1 Interactive Waveform & A/B Audition] 破音波形可视化标红与局部修补前后 A/B 盲听对比**：在桌面端 Mode 1 面板接入干声波形峰值渲染、破音区间红色高亮点击定位，以及局部神经重绘前/后即时切换试听。 — Round 14
- [x] **[Mode 3 L3 Public Sourcing Downloader] 全网公开音源自动抓取执行器**：在 `veora-core::hunter` 为 L3 寻声计划增加受控的 `yt-dlp` 公开干声/角色歌自动下载与时长预算控制，真正打通无素材前提下的“一句话全自动拉源→提纯→训练→翻唱”。 — Round 15
- [x] **[Red-Team / Prune] Round 16 红队压测与瘦身剪枝轮**：审查神经节点协议一致性、外部子进程安全隔离（参数注入/超时/磁盘配额）、桌面端渲染性能与全链路 RTF/RSS 复测，并修复 Windows CI 红灯。 — Round 16
- [x] **[Mode 1 Batch Auto-Patch & Undo Stack] 多破音队列一键批量手术级重绘与撤销栈**：在 `veora-core::patch` 与桌面端 Mode 1 支持按严重度排序对多处破音窗口顺序执行神经重绘（窗口外逐比特零损伤），并提供修补快照撤销/重做与多段 A/B 对比。 — Round 17
- [x] **[Mode 3 L1 Community Auto-Download] 社区 RVC v2 音模受控下载与自动入库**：在 `veora-core::hunter` 为 L1 社区命中（HuggingFace `.pth`/`.index`）增加带大小上限、路径安全校验与 SHA-256 记录的流式下载器并自动注册至 `CharacterAssetVault`。 — Round 18
- [x] **[Desktop Live Events & Node Diagnostics] 桌面端实时阶段进度流与神经节点自检探针**：通过 Tauri Event 向 Mode 2/3 前端实时推送拉源/提纯/训练/翻唱阶段进度，并在节点面板增加一键端到端能力自检诊断。 — Round 19
- [x] **[Red-Team / Prune] Round 20 红队压测与瘦身剪枝轮**：审查批量重绘内存峰值、社区下载路径穿越与磁盘配额隔离、全链路 RTF/RSS 复测与死代码零容忍审计。 — Round 20
- [x] **[Mode 1/3 Multi-Stem Audition Player] 成品母带与分离人声/伴奏同步多轨试听器**：在桌面端 Mode 3 执行战报接入 Web Audio API 同步多轨切换（母带 / 翻唱干声 / 原曲伴奏即时独奏对比），一键无缝转交 Mode 1 局部精修。 — Round 21
- [x] **[Mode 2 Slice Audition & Manual Pruner] 声纹提纯切片试听与人工复核剔除器**：在桌面端 Mode 2 提纯战报展示保留切片明细、支持单条片段即时试听与人工剔除重导出，在提交远程 GPU `/v1/train` 炼丹前实现 100% 人工把关。 — Round 22
- [x] **[Mode 3 Vault Health & Asset Manager] 角色资产库完整性巡检与全生命周期管理**：为 `CharacterAssetVault` 增加删除/编辑别名/校验本地 `.pth` 与 `.index` 路径存活及 SHA-256 指纹的后端与桌面端 UI，并支持一键设为 Mode 1 局部重绘目标音色。 — Round 23
- [x] **[Red-Team / Prune] Round 24 红队压测与瘦身剪枝轮**：审查多轨音频解码内存峰值、切片复核路径安全与 Vault 原子持久化一致性，全链路 RTF/RSS 复测与死代码零容忍审计。 — Round 24
- [x] **[Local ONNX Backend] 基于 ort 2.0 的纯 Rust 本地神经推理后端（Mel-Band RoFormer + RMVPE ONNX）**（Radar 2026-12-26）：在 `veora-core` 新增可选 `local-onnx` feature，基于 `ort 2.0` + ONNX Runtime（CUDA / CoreML / DirectML / CPU EP）实现与 `neural_bridge` 同构的本地离线推理接口，支持零 Python 单二进制本地执行高精度人声分离与 F0 提取。 — Round 27
- [x] **[Mastering QC] ITU-R BS.1770-4 集成响度（LUFS）与 4x True-Peak 真峰值纯 Rust 母带归一化**（Radar 2026-12-26）：在 `veora-dsp` 实现零依赖纯 Rust K-weighting 响度计与 4x 过采样 True-Peak 限幅器，接入 Mode 3 混音母带导出与 Mode 1 局部修补后响度一致性校准（目标 -14 LUFS / <= -1.0 dBTP），杜绝高音削波与修补段音量跳变。 — Round 25
- [x] **[CLI Vault & Slice Manager] CLI 全生命周期资产管理与切片剔除子命令 (`veora vault` / `veora curate-prune`)**：在 `veora-cli` 补齐 `veora vault list|health|update|remove` 与 `veora curate-prune` 子命令及 `--json` 输出，实现纯终端无头自动化运维与桌面端 100% 能力对齐。 — Round 26
- [x] **[Red-Team / Prune] Round 28 红队压测与瘦身剪枝轮**：审查新增本地推理/母带响度与 CLI 资产管理链路的峰值内存、跨平台兼容、静默降级零容忍审计及全链路 RTF/RSS 复测。 — Round 28
- [x] **[Desktop Local ONNX Panel] 桌面端本地 ONNX 后端配置与就绪状态面板**：在 Tauri IPC 与 `ThreeModeStudioDrawer` 节点栏接入 `get_local_onnx_status` / `configure_local_onnx`，支持一键配置 `ORT_DYLIB_PATH`、Mel-Band RoFormer / RMVPE `.onnx` 路径与 EP（Auto/CUDA/CoreML/DirectML/CPU）并实时展示就绪徽章。 — Round 29
- [x] **[Mode 1/3 Master Export & Loudness Preset] 桌面端一键导出 24-bit WAV/FLAC 母带与流媒体响度预设**：为 Mode 3 成品与 Mode 1 精修后干声增加流媒体母带预设（Spotify -14 LUFS / Apple Music -16 LUFS / Bilibili -14 LUFS / Club -11 LUFS）与 24-bit FLAC/WAV 一键导出，实时回报验证后的 `MasteringQcReport`。 — Round 30
- [x] **[Mode 2/3 Dataset Augmentation & De-Reverb Pre-Clean] 人工喂料/全网拉源前置去混响与静音切分加速**：在 `veora-core::dataset::curate_dataset_files` 增加可选 `--pre-dereverb` 开关（联动远端 UVR-DeReverb 或纯 Rust 谱去混响）与批量并行提纯，进一步提升 RVC v2 48k 炼丹底噪纯净度。 — Round 31
- [x] **[Red-Team / Prune] Round 32 红队压测与瘦身剪枝轮**：审查桌面端 Local ONNX 配置、母带导出与数据集前置去混响链路的峰值内存、静默降级与全链路 RTF/RSS 复测。 — Round 32
- [x] **[Local ONNX RVC v2] 纯 Rust 本地 ONNX 声学转换链路（ContentVec + RVC v2 ONNX）**：扩展 `veora-core::local_onnx`，在 Mel-Band RoFormer + RMVPE 基础上接入本地 ContentVec/HuBERT 特征提取与 RVC v2 ONNX 推理后端，向零 Python 离线录音棚级翻唱闭环推进。 — Round 33
- [x] **[Mode 1 Pitch Curve & Per-Window Controls] 破音波形 F0 音高曲线叠加与单窗参数微调**：在 Mode 1 交互波形上叠加提取的 F0 音高轨迹以直观识别跑调/八度跳变，并支持在局部神经重绘前针对当前破音窗口微调半音移调、共振峰偏移与辅音保护系数。 — Round 34
- [x] **[Mode 2/3 Live Training Telemetry & Cancel] 远程 GPU 炼丹实时 Loss 曲线与取消控制**：在 `services/neural-node`、`veora-core::neural_bridge`、Tauri IPC 与桌面端 Mode 2/3 面板补齐 `/v1/train` 生成器/判别器 Loss、ETA 回报、迷你收敛曲线及安全中止训练能力。 — Round 35
- [ ] **[Red-Team / Prune] Round 36 红队压测与瘦身剪枝轮**：审查本地 ONNX RVC 推理峰值内存、F0 曲线渲染与训练中止状态机边界，复测全链路 RTF/RSS 与死代码零容忍审计。
