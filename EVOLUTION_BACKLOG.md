# Veora Evolution Backlog

高杠杆进化提案池（按 3:1 进化/剪枝机制推进，每轮认领 1 项并标记已消费）。

- [x] **[Mode 1] 自动破音巡检与手术级局部精修引擎** (`veora-dsp::qc` + `veora-core::patch` + CLI `inspect-qc`/`patch` + Tauri) — Round 1 (`5c727a6`)
- [x] **[Mode 2] 人工批量喂料声纹提纯与数据集炼丹前置管道** (`veora-dsp::purity` + `veora-core::dataset` + CLI `curate` + Tauri) — Round 2 (`d7c2372`)
- [x] **[Mode 3] 一句话全自动 AI 寻声瀑布流引擎与角色资产库** (`veora-core::hunter` + CLI `hunt` + Tauri `hunt_voice_for_prompt`/`list_character_assets`/`register_character_asset`) — Round 3
- [x] **[Red-Team / Prune] Round 4 红队压测与瘦身剪枝轮**：清理 `veora-core` 未使用依赖 `tracing` 警告、音频管线 RTF/内存拷贝热路径审计、核查全链路静默降级告警与跨平台边界单测加固。 — Round 4
- [x] **[Desktop UI] 三态工作站统一入口与波形破音标红面板**：在 `apps/desktop` 接入已有音模（破音标红+局部重绘）、人工批量喂料提纯、AI 一句话寻声三态视图。 — Round 5
- [ ] **[Neural Bridge] 原生高保真神经翻唱后端桥接（BS-RoFormer + RMVPE + RVC v2 / Seed-VC）**：在不破坏纯 Rust 客户端轻量化前提下，提供统一可插拔的录音棚级神经推理节点接入协议。
