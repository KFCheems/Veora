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
- [ ] **[Red-Team / Prune] Round 12 红队压测与瘦身剪枝轮**：覆盖训练轮询状态机、局部神经重绘窗口对齐精度、全链路 RTF/内存复测与死代码零容忍审计。
