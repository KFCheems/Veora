# Veora Evolution Backlog

## [P0] v2-next 收口验收与合入 main 发新 Release（来源：2026-12-27 周度架构审计）
- **状态**：已完成（已消费 — Round 58，已合入 `main` 并发布 `v0.3.0` Release Tag）
- **背景**：`v2-next` 已累计 65+ commits 并打通本地纯 Rust `ort 2.0` ONNX 链路、三态工作台 UI 与 BS.1770-4 LUFS 质检，而 GitHub Release 仍停留在 `v0.2.0`。
- **验收目标**：
  1. [x] 梳理 `v2-next` 相对 `main` 的核心变更，同步更新 README、版本号（`0.3.0`）与 `CHANGELOG.md`；
  2. [x] 确认全工作区测试（151 Rust + 86 `local-onnx` + 4 Python）、`--locked` CLI Release 构建、桌面端构建与 `clippy -D warnings` 0 警告；
  3. [x] 无损 fast-forward 合入 `main`、推送 `v0.3.0` Release Tag 触发三端发版流水线并推送飞书里程碑战报。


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
- [x] **[Red-Team / Prune] Round 36 红队压测与瘦身剪枝轮**：审查本地 ONNX RVC 推理峰值内存、F0 曲线渲染与训练中止状态机边界，复测全链路 RTF/RSS 与死代码零容忍审计。 — Round 36
- [x] **[Local ONNX Chunked RVC v2] 长曲目滑动窗分块本地 ONNX RVC v2 推理**：为 `veora-core::local_onnx::convert_vocal_rvc_local_onnx` 增加长曲目（>30s）Hann 交叉淡入淡出分块推理，避免 4 分钟全曲 ContentVec/RVC 张量内存爆炸，真正打通纯 Rust 单二进制长歌离线高保真转换。 — Round 37
- [x] **[Mode 1 Pitch-Brush & Quick Repair] Mode 1 波形音高画笔微调与单句修复闭环**：支持在 Mode 1 交互波形 F0 曲线上点击/框选目标乐句直接设定半音微调与共振峰偏移并一键局部神经重绘，配合撤销栈与 A/B 盲听形成专业调教体验。 — Round 38
- [x] **[Mode 3 Batch Cover Queue & Vault Auto-Tagging] 角色资产音域自动标注与批量翻唱队列**：为 `CharacterAssetVault` 自动标注角色中位音高/音域范围标签以辅助自动推荐移调，并支持 Mode 3 多曲目队列顺序执行翻唱与母带导出。 — Round 39
- [x] **[Red-Team / Prune] Round 40 红队压测与瘦身剪枝轮**：审查分块 ONNX 拼接相位/峰值内存、批量队列并发与取消边界，复测全链路 RTF/RSS 与死代码零容忍审计。 — Round 40
- [x] **[Mode 1 Backing-Context Audition & Instant Remix] Mode 1 精修干声带伴奏实时混音盲听与一键重混母带**：支持在 Mode 1 局部精修后直接叠合原曲伴奏进行同步试听与响度/人声电平微调，一键导出精修后完整混音母带。 — Round 41
- [x] **[Mode 2/3 Dataset Readiness Gate] 炼丹前数据集就绪度量化评估与低纯度自动调参重筛**：在 `veora-core::dataset` 与桌面端 Mode 2 为提纯结果增加 0–100 炼丹就绪评分（总有效时长/信噪比/音高覆盖/声纹凝聚度）与风险告警，避免低质素材浪费远程 GPU 训练算力。 — Round 42
- [x] **[Mode 3 Batch Queue Live Cancel & Resume] 桌面端批量翻唱队列安全中止与失败项断点续跑**：在 Tauri `AppState` 接入共享取消标志与 `cancel_batch_cover_queue` IPC，并支持跳过已完成曲目仅重试失败项，完善长队列工业级可控性。 — Round 43
- [x] **[Red-Team / Prune] Round 44 红队压测与瘦身剪枝轮**：审查 Mode 1 伴奏重混对齐精度、数据集评分边界与批量队列取消/续跑并发安全，复测全链路 RTF/RSS 与死代码零容忍审计。 — Round 44
- [x] **[Local ONNX Feature Index Blending] 本地 ONNX RVC v2 特征索引检索混合（`index_rate`）**：在 `veora-core::local_onnx` 新增纯 Rust 特征向量索引加载与最近邻加权混合（`.veora_index` / 兼容特征矩阵），在不引入 Python/FAISS 重依赖的前提下显著提升本地离线 RVC v2 的音色还原度。 — Round 45
- [x] **[Mode 1/3 Studio Harmony Stem] 一键三度/八度和声轨生成与重混独立电平控制**：在 `veora-dsp::mixer` 与 Mode 1 重混/Mode 3 成品导出中接入可选自动和声轨生成与电平微调，提升翻唱成品录音棚层次感。 — Round 46
- [x] **[Desktop Session Persistence] 三态工作站本地会话快照持久化与断点恢复**：自动持久化 Mode 1/2/3 工作台配置、批量队列与最近工程路径，重启桌面端后一键续接未完成工作流。 — Round 47
- [x] **[Red-Team / Prune] Round 48 红队压测与瘦身剪枝轮**：审查本地索引检索内存与检索复杂度、和声轨相位一致性及会话持久化原子性，复测全链路 RTF/RSS 与死代码零容忍审计。 — Round 48
- [x] **[Local ONNX Session Pool & Quantization] ONNX 会话常驻 LRU 缓存池与 FP16/INT8 执行优化**（Radar 2026-12-27）：在 `veora-core::local_onnx` 引入带内存上限的 `ort::Session` 常驻复用池与 Graph Optimization Level 3，避免 Mode 1 连续局部重绘与 Mode 3 批量队列反复冷加载 Mel-Band RoFormer / RMVPE / RVC v2 模型权重，显著降低批处理延迟。 — Round 49
- [x] **[Realtime Live VC Preview] 基于纯 Rust 环形缓冲与 VAD 门控的低延迟麦克风实时选音色试音**（Radar 2026-12-27）：复用 `local-onnx` 分块 RVC v2 推理链路与静音 VAD 门控（防静音伪影），提供低延迟麦克风实时试听目标音模能力，选定角色音色后再进入整曲翻唱或精修。 — Round 50
- [x] **[Mode 3 Smart Cover Report & Stem Zip Exporter] 成品翻唱一键打包归档（母带/干声/伴奏/和声/QC 报告）**：在 `veora-core` 与桌面端 Mode 1/3 增加一键导出完整工程归档目录与 JSON/Markdown 制作战报，方便二次混音与跨设备分发。 — Round 51
- [x] **[Red-Team / Prune] Round 52 红队压测与瘦身剪枝轮**：审查 ONNX LRU 会话池显存/内存驱逐边界、实时试音环形缓冲锁自由安全性及工程导出路径穿越防护，复测全链路 RTF/RSS 与死代码零容忍审计。 — Round 52
- [x] **[Mode 1/3 Vocal Expression & Breath/Vibrato Preserver] 气声/颤音表现力保留与智能呼吸门控**：在 `veora-dsp::mixer` 与 Mode 1/3 混音及局部精修中接入可调气声保留/呼吸抑制与轻度动态压缩（Soft-Knee Vocal Comp），避免翻唱干声在伴奏中“发飘”或“贴脸过干”。 — Round 53
- [x] **[Mode 2/3 Dataset Pitch & Phoneme Coverage Analyzer] 炼丹数据集音域覆盖与元音均衡诊断**：在 `veora-core::dataset` 与 Mode 2 就绪度面板补充角色素材的 MIDI 音高直方图、高音区样本稀缺告警与针对性补料建议，进一步降低 RVC v2 48k 高音破音率。 — Round 54
- [x] **[Mode 3 Duet / Multi-Character Phrase Router] 双角色/多角色按乐句自动合唱编排**：扩展 `veora-core::hunter`、CLI 与 Mode 3 面板，支持指定两个角色按乐句能量/段落时间轴交替主唱与副歌合声，一轨输出双人 AI 翻唱。 — Round 55
- [x] **[Red-Team / Prune] Round 56 红队压测与瘦身剪枝轮**：审查动态压缩/呼吸门控相位与零分配热路径、数据集音高直方图边界及双角色编排内存峰值，复测全链路 RTF/RSS 与死代码零容忍审计。 — Round 56
- [x] **[Mode 2/3 Smart Near-Duplicate Slice Deduplicator] 炼丹数据集智能去重与重复副歌裁剪**：在 `veora-dsp::purity`、`veora-core::dataset`、CLI 与桌面端 Mode 2 接入基于 67-D 声纹嵌入 + 增益无关 32-bin 时序能量/过零率包络的近重复切片去重器，按信噪比与声纹纯度择优保留，自动剔除重复副歌与重复上传片段，防止 RVC v2 48k 训练过拟合。 — Round 57
- [x] **[Mode 3 Autonomous One-Click Duet Pipeline] 一句话双角色全自动寻声合唱闭环**：扩展 `veora-core::hunter`、CLI 与 Mode 3 面板，支持单曲原歌 + 双角色名一键自动分离伴奏→双角色分别寻声/转换与自动移调→乐句编排合唱→BS.1770-4 母带重混。 — Round 59
- [x] **[Mode 1/3 Reference Track Tone & Spectral Balance Matcher] 参考曲目频谱均衡与母带音色匹配**：在 `veora-dsp::mixer` 与 Mode 1/3 混音导出中接入可选参考音频 1/3 倍频程平滑频谱包络匹配（温和 ±4 dB 安全限幅），提升人声与伴奏融合度。 — Round 61
- [x] **[Red-Team / Prune] Round 60 红队压测与瘦身剪枝轮**：审查近重复切片去重复杂度与边界、全自动双角色编排内存峰值及频谱匹配相位安全，复测全链路 RTF/RSS 与死代码零容忍审计。 — Round 60
- [x] **[Mode 1/3 Vocal Timing & Phrase Micro-Alignment] 翻唱干声乐句起始点微对齐校准**：在 `veora-dsp::alignment` 与 Mode 1/3 混音链路中接入基于 GCC-PHAT 乐句级局部时延估计（±40 ms 安全限幅 + Hann 无缝拼接），自动校正神经翻唱后偶发的局部抢拍/拖拍漂移。 — Round 62
- [x] **[Mode 2/3 Multi-Speaker Cluster Selector] 多人混音/对话素材多声纹簇自动发现与一键切换**：扩展 `veora-dsp::purity` 与 `veora-core::dataset`，从多人视频/合唱素材中自动识别 Top-K 主导声纹簇并允许一键指定保留簇，无需手工剪辑即可提纯目标角色。 — Round 63
- [x] **[Red-Team / Prune] Round 64 红队压测与瘦身剪枝轮**：审查参考曲目频谱匹配相位/内存、人声乐句微对齐边界及多说话人声纹簇复杂度，复测全链路 RTF/RSS 与死代码零容忍审计。 — Round 64
- [x] **[Mode 1/3 Vocal Plosive & Adaptive De-Esser Guard] 翻唱干声喷麦低频瞬态抑制与自适应齿音控制**：在 `veora-dsp::mixer` 与 Mode 1/3 混音及局部精修前置链中接入 40–110 Hz 动态喷麦防爆抑制与可调齿音衰减，消除近麦干声喷麦与神经翻唱高频刺耳齿音。 — Round 65
- [x] **[Mode 2/3 Long-Recording Streaming Chunker & Energy Map] 超长直播/录屏素材流式分段清洗与静音剥离**：为 `veora-core::dataset` 与 Mode 2 提纯管线增加大文件流式分块解码与能量活动分布图，降低 30+ 分钟单文件喂料内存峰值并加速炼丹前置切片。 — Round 66
- [x] **[Mode 1/3 LUFS-Matched A/B Blind Audition & Spectral Diff HUD] 响度对齐盲听对比与参考频谱差值可视化**：在桌面端 Mode 1/3 为参考音色匹配与局部精修接入响度对齐（LUFS-Matched）盲听开关与 9-band 频谱校正柱状图，避免“响度错觉”误判音质。 — Round 67
- [x] **[Red-Team / Prune] Round 68 红队压测与瘦身剪枝轮**：审查喷麦/齿音动态链路零分配热路径、长文件流式分块内存峰值与桌面端频谱差值渲染边界，复测全链路 RTF/RSS 与死代码零容忍审计。 — Round 68
- [x] **[Local ONNX Bandwidth Extension] 纯 Rust local-onnx 集成音频带宽扩展/高频修复（Apollo / FlashSR ONNX）**（Radar 2026-12-28）：在 `veora-core::local_onnx` 增加可选带宽扩展 ONNX 阶段，针对 Mode 2/3 全网拉源的有损/16kHz 截断干声自动执行 48kHz 高频重建，显著提升 RVC v2 48k 炼丹空气感与高频自然度。 — Round 70
- [x] **[Mode 2 Dataset Spectral Ceiling Audit] 数据集有效高频截止频率检测与假无损识别**（Radar 2026-12-28）：在 `veora-dsp::purity` 与 Readiness Gate 中通过 STFT 高频能量滚降点自动识别低码率转码/15.5 kHz 硬截断素材，在炼丹前自动标黄提示或触发带宽扩展修复。 — Round 69
- [x] **[Mode 1/3 LRC/SRT Lyric-Synced QC Navigator & Lyric-Guided Duet Router] 歌词时间轴同步破音定位与双人合唱按句直指分配**：新增纯 Rust 零依赖 `veora-core::lyrics`（支持 LRC 多时间戳/`[offset]`、SRT、`[A]/[B]/[合]` 角色标签与 2 MiB/NaN/BOM 防护），在 Mode 1 将破音缺陷自动绑定至对应歌词句并提供点击即框选的歌词乐句导航条，在 Mode 3 支持按 `.lrc/.srt` 歌词句边界及角色标签驱动双角色合唱编排（CLI `veora inspect-qc/duet --lyrics` + Tauri `parse_lyrics_input` + Desktop UI）。 — Round 71
- [x] **[Red-Team / Prune] Round 72 红队压测与瘦身剪枝轮**：消除 `veora-dsp::purity::estimate_effective_bandwidth_hz` 全长单声道分配（直采 24 窗 + 栈 Hann 窗）、消除 `local_onnx::enhance_bandwidth_local_onnx` 48 kHz 同采样率整轨 clone 与立体声双倍累加器分配、封堵 `dataset::curate_dataset_files_with_options` 在 `StrictStudio` 下 BWE 运行时异常静默回退并改为 O(1) 切片索引更新、将 `lyrics::parse_lyrics_file` 加固为无 TOCTOU 竞态的 `File::take` 硬上限读取并修复双语同时间戳 LRC 结束时间；复测 214s 真音频全链路 RTF/RSS 与零死代码审计。 — Round 72
- [x] **[Mode 1/3 Studio Vocal Stereo Micro-Doubler & Ducking Ping-Pong Delay Throw] 录音棚级人声立体声微加倍与侧链闪避乒乓延迟尾音**：在 `veora-dsp::mixer` 新增有界环形缓冲零整轨克隆流式引擎 `VocalSpaceFxParams`/`VocalSpaceFxReport`/`apply_vocal_space_fx_in_place`（220 Hz–7.5 kHz 限带 Haas L=11ms/R=19ms + `±0.45ms @ 0.55Hz` 反相微调制加倍 + 320 Hz–4.2 kHz 温暖带通 `L=T/R=0.5T` 人声包络侧链闪避最高 -14 dB 乒乓延迟，未启用时零分配逐比特透传），在和声轨音高追踪之后接入 `remix_vocal_with_backing_file`，贯通 CLI `veora remix --doubler --delay-throw --delay-ms --delay-feedback` 与桌面端 Mode 1 重混面板滑块及遥测显示。 — Round 73
- [x] **[Mode 1/3 Automatic Backing Tempo (BPM) Detection & Beat-Synced Vocal Delay Throw] 伴奏自动 BPM 节拍检测与拍点锁定延迟尾音**：在 `veora-dsp::phrase` 新增零整轨拷贝有界流式节拍检测器 `TempoEstimate`/`estimate_tempo_bpm`（低频 `<250 Hz` + 全频段多带 log-energy 起始强度包络 + 谐波增强自相关与 `118 BPM` 温和先验 + 抛物线插值，覆盖 `60..=180 BPM`）；在 `veora-dsp::mixer` 新增 `DelaySyncMode`（`FreeMs` / `Eighth` / `DottedEighth` / `Quarter`）并在 `remix_vocal_with_backing_file` 自动从伴奏轨估测 BPM 锁定乒乓延迟拍点，贯通 CLI `veora remix --delay-sync` 与桌面端 Mode 1 重混面板节拍同步选择器及 BPM 战报徽章。 — Round 74
- [x] **[Mode 1/3 Dynamic Mid-Side Vocal-Pocket Carving] 动态中置人声避让挖槽（M/S Pocket Carving）**：在 `veora-dsp::dynamics` 为 `PocketDuckerParams` 新增 `mid_only: true`（默认开启）并在 `SidechainPocketDucker::process_stereo` 增加 NaN/Inf 净化，仅对伴奏 Mid 声道执行动态钟形避让（biquad CPU 减半），立体声 Side 吉他/合成器/铺底逐比特零损伤保留；贯通 `veora-dsp::mixer`、`veora-core::hunter`、CLI `veora remix --no-mid-side-pocket --pocket-depth-db` 与桌面端 Mode 1 重混面板 M/S 开关、避让深度滑块及战报徽章。 — Round 75
- [x] **[Red-Team / Prune] Round 76 红队压测与瘦身剪枝轮**：修复 `veora-dsp::dynamics::SidechainPocketDucker::process_stereo` 在 `mid_only: false` 分支未净化 NaN/Inf 伴奏样本导致的 biquad 状态永久毒化，以及运行期 `mid_only: true -> false` 切换时 `bell_r` 残留零系数静音右声道隐患（新增 `last_mid_only` 实时同步重算）；修正 `veora-dsp::mixer::remix_vocal_with_backing_file` 返回的 `mid_side_pocket` 字段使其如实反映 `pocket_ducker.enabled`；复用 `veora-dsp::phrase::estimate_tempo_bpm` 的 `ac_table` 缓存消除 `2*lag`/`3*lag` 重复自相关计算；补齐 `mid_only` 切换/NaN 与直流偏移红队断言，全链路门禁与零死代码审计通过。 — Round 76
- [x] **[Mode 1/3 Automatic Vocal-to-Backing Balance & Vocal Rider] 自动人声推子骑乘与主歌/副歌动态平衡**：在 `veora-dsp::mixer` 新增零整轨拷贝流式引擎 `VocalRiderReport`/`apply_auto_vocal_rider_in_place`（150 ms 窗 / 20 ms 步长追踪人声与伴奏短时 RMS 差值，采用抗双峰偏置的四分位均值 IQM 锚定目标响度差，仅在 `> -45 dBFS` 有效发声帧于 `±4.0 dB` 内平滑骑乘推子并按 80 ms 跟踪 / 220 ms 归零回落保护呼吸与静默段不抬底噪，逐样本线性插值无拉链噪声，未启用时零分配逐比特透传，NaN/Inf 全净化），在和声/空间效果/母带压缩之前接入 `remix_vocal_with_backing_file`，贯通 `veora-core::hunter`、CLI `veora remix --vocal-rider` 与桌面端 Mode 1 重混面板「推子骑乘」滑块及遥测徽章。 — Round 77
- [x] **[Mode 1/3 2x-Oversampled Analog Vocal Warmth & Harmonic Exciter] 2x 过采样模拟电子管/磁带人声暖声激励器**：在 `veora-dsp::mixer` 新增零整轨拷贝流式引擎 `VocalWarmthReport`/`apply_vocal_warmth_exciter_in_place`（220 Hz–6.8 kHz 限带并联非对称电子管/磁带饱和 + 2x 过采样二阶 Butterworth 抗混叠抽取 + 20 Hz 直流阻断 + 有界 RMS 自动响度补偿保持听感响度中性，未启用时零分配逐比特透传，NaN/Inf 全净化），在推子骑乘之后接入 `remix_vocal_with_backing_file`，贯通 `veora-core::hunter`、CLI `veora remix --vocal-warmth` 与桌面端 Mode 1 重混面板「模拟暖声」滑块及谐波遥测徽章。 — Round 78
- [x] **[Mode 1/3 One-Click Studio Mix Archetype Engine & Mode 3 Full Studio Chain Unification] 一键录音棚流派混音预设引擎与 Mode 3 全链路母带统一**：在 `veora-dsp::mixer` 新增 `StudioMixProfile`（`Custom` / `CleanStudio` / `PopRadio` / `AnimeJpop` / `BalladIntimate` / `RockArena`）与 `StudioMixProfileSpec` 预设配方解析器；在 `veora-core::hunter` 将 Mode 3 全自动一句话翻唱与 R73–R78 录音棚全链（自动推子骑乘 + 2x 模拟暖声激励 + BPM 同步闪避延迟/微加倍 + M/S 中置人声挖槽 + FDN 混响）彻底打通；贯通 CLI `veora remix`/`veora hunt --mix-profile` 与桌面端 Mode 1 滑块实时联动预设选择器及 Mode 3 风格预设下拉框。 — Round 79
- [x] **[Red-Team / Prune] Round 80 红队压测与瘦身剪枝轮**：修复 `veora-dsp::mixer::apply_auto_vocal_rider_in_place` 在 `n_frames < 32` 时的 `.clamp(32, win)` Panic、无发声帧早退未净化 NaN/Inf 及人声长于伴奏时的跳变爆音（平滑过渡回 unity 并预分配向量）；收口 `apply_vocal_warmth_exciter_in_place` 自动补偿后 `[-1.5, 1.5]` 峰值边界与死区遥测精度；修复桌面端 Mode 1/3 选择风格预设后再手调滑块被残留预设静默覆盖的真实交互 Bug 并同步 `AutonomousCoverOutcome` TS 类型；补齐红队单测，全链路 7 项门禁与零死代码审计通过。 — Round 80
- [x] **[Mode 1/3 Vibrato-Preserving Studio Vocal Intonation Tuner] 保留自然颤音的录音棚级人声音准精修引擎**：在 `veora-dsp::phrase` 新增 `DetectedScale::nearest_scale_midi`，在 `veora-dsp::mixer` 新增零整轨拷贝原地流式音准精修器 `VocalIntonationReport`/`apply_vocal_intonation_tuner_in_place`（20 ms YIN-FFT + Krumhansl-Schmuckler 24 调式自动识别与低置信度半音阶回退，±80 ms 同音窗中心音高分离保留 4–7 Hz 自然颤音，±8 音分死区无损透传、±55 音分限幅 40 ms 平滑回归，`LivePitchShifter` 仅作用于发声段不损伤辅音/呼吸，未启用零分配逐比特透传），前置接入 `remix_vocal_with_backing_file`（和声与空间效果自动继承校准后音高）与 `StudioMixProfileSpec`、`veora-core::hunter`、CLI `veora remix`/`veora hunt --vocal-tuner` 及桌面端 Mode 1「音准精修」滑块与准度前后对比遥测徽章。 — Round 81
- [ ] **[Local ONNX CTC Forced Alignment] 纯文本歌词毫秒级字/音素自动打轴与清辅音咬字保护掩码**（Radar 2026-12-29）：在 `veora-core::local_onnx` 新增基于 Wav2Vec2/HuBERT CTC 的纯 Rust 帧级单调强迫对齐阶段，输入纯文本歌词即可自动产出毫秒级 LRC/SRT 时间轴供 Mode 1/3 导航与合唱分配，同时为音准精修与局部重绘提供清辅音边界掩码防止咬字发糊。
- [x] **[Mode 1/3 Vocal Formant & Register Auto-Matcher] 跨性别/大跨度移调共振峰自适应保护**（Radar 2026-12-29）：在 `veora-dsp::mixer` 新增零相位实倒谱声道共振峰保护引擎 `recommend_formant_shift_semitones`、`VocalFormantReport` 与 O(1) 流式原地处理 `apply_vocal_formant_shift_in_place`（2048 点 75% Hann OLA + 3 帧前滚严格 COLA=1.5，~1.5 ms 升余弦实倒谱声道包络分离，80 Hz–10.5 kHz ±12 dB 安全限幅包络扭曲零损伤保留基频/颤音/相位，RMS 自动响度补偿、NaN/Inf 净化与未启用零分配逐比特透传），在 Mode 3 大跨度移调（`|Δst| >= 5`）自动反向补偿消除“花栗鼠”/闷糊失真，贯通 Mode 1 `remix_vocal_with_backing_file`、Mode 3 `veora-core::hunter`、CLI `veora remix`/`veora hunt --vocal-formant`/`--no-auto-formant` 与桌面端 Mode 1「共振峰」滑块及遥测徽章。 — Round 82
