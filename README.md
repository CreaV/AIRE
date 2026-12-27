# AIRE · Full-Duplex Embodied Voice AI Platform

**AIRE**（AI Runtime Engine）是一套融合 **超低延迟全双工语音对话**、**声纹身份锁**、**Agent Loop + 知识库 + 三层记忆**、**智能家居（Home Assistant / MQTT）** 与 **具身机器人（MentorPi ROS2 / VLA 自主视觉导航）** 的统一语音智能体平台。

它在单张 **12 GB 消费级 GPU**（如 RTX 4070 / 4070 SUPER）上即可完整运行本地 ASR、克隆音色流式 TTS、离线量化 LLM 与 0 显存 CPU TurnGate，同时原生支持 **Web 全双工工作台 (`/ws/voice`)** 与 **硬件语音边缘端 (`/ws/edge`)** 共享同一个大脑、记忆、知识库与具身控制能力。

---

## 核心架构

```
   ┌───────────────────────────────┐        ┌────────────────────────────────────────┐
   │   Web 全双工工作台 (React)     │        │   硬件边缘终端 (PC / 树莓派 / 音箱)     │
   │  16kHz PCM AudioWorklet       │        │  openWakeWord / Silero VAD / ALSA I/O  │
   │  对话 · 音色克隆 · 声纹 · 工具  │        │  本地 FastIntent + Sherpa-ONNX 离线兜底 │
   └──────────────┬────────────────┘        └───────────────────┬────────────────────┘
                  │ /ws/voice                                   │ /ws/edge (AIRE Protocol)
                  └──────────────────────┬──────────────────────┘
                                         ▼
              ┌─────────────────────────────────────────────────────┐
              │       AIRE 统一中央大脑 (FastAPI :8000, CPU)        │
              │                                                     │
              │  ① 0ms 极速家居直通 (FastIntent → Home Assistant)    │
              │  ② 多用户认证 · 个性人格 · 混合 RAG 知识库 · 三层记忆 │
              │  ③ 统一 Agent Loop (Auto / Cloud Vertex AI / Local) │
              │  ④ 工具生态: 天气/联网搜索/代码/DAG/MCP/Python插件   │
              │  ⑤ 具身工具: HA · MQTT · MentorPi ROS2 · VLM 自主寻物│
              └─────┬────────────┬──────────────────┬───────────────┘
                    │            │                  │
        ┌───────────▼──┐  ┌──────▼──────────┐  ┌────▼──────────────────────────┐
        │ Qwen3-ASR    │  │ Qwen3-TTS       │  │ CPU TurnGate (:8103, 0 VRAM)  │
        │ 0.6B (:8101) │  │ 0.6B (:8102)    │  │ • Smart Turn v3.2 ONNX 韵律   │
        │ INT8 + CUDA  │  │ GGML Q8_0+Q8_0  │  │ • ERes2Net 声纹锁 (注册/动态)  │
        │ Graph ~70ms  │  │ 流式 TTFA ~80ms │  │ • 扬声器回声重叠过滤 (0ms)    │
        └──────────────┘  └─────────────────┘  │ • Qwen3.5-2B GBNF 语义裁判    │
                                               └──────────────┬────────────────┘
                                                              │
                                               ┌──────────────▼────────────────┐
                                               │ Local Offline LLM (:8104)     │
                                               │ Qwen3.5-2B-UD-Q5_K_XL (CUDA)  │
                                               │ llama.cpp FA · ~22ms TTFT     │
                                               └───────────────────────────────┘
```

---

## 核心特性

### 1. 全双工超低延迟语音引擎
- **本地 ASR (`:8101`)**：`Qwen3-ASR-0.6B` + `torchao` INT8 权重量化 + `StaticCache` + CUDA Graph，识别延迟 ~70 ms。
- **本地流式克隆 TTS (`:8102`)**：`Qwen3-TTS-12Hz-0.6B-Base` GGML `Q8_0 + Q8_0` CUDA Flash Attention 推理，支持 **3 秒零样本音色克隆**，首包音频延迟（TTFA）~80 ms，配合前端 `180s` 环形缓冲 `AudioWorklet` 与平滑淡入淡出彻底消除跳字与爆音。
- **0 显存 CPU TurnGate (`:8103`)**：
  - **Smart Turn v3.2**（8.3 MB INT8 ONNX）：直接从原始语音韵律/语调判断话轮是否说完（~17 ms），防抢话。
  - **声纹身份锁（ERes2Net ONNX）**：复用 `sherpa-onnx` ERes2Net 声纹模型，支持 **主人注册声纹 (`enrolled`)** 与 **首讲人动态锁定 (`dynamic`)**，旁人/电视声音自动过滤，并可在 Web 设置页直接麦克风录音注册。
  - **Echo-Overlap Guard**：0 ms 识别扬声器外放回声，防止 AI 被自己声音打断。
  - **Qwen3.5-2B GBNF 语义裁判**：25–35 ms 单步确定性判定 `WAIT / IGNORE / CHAT / DOCS / TOOL / CANCEL` 与 `YIELD / CONTINUE`，精准拒识纯口头禅、自言自语和旁人闲聊。
- **云/端三模式平滑切换 (`auto` / `cloud` / `local`)**：在线走 GCP Vertex AI（如 Gemini 3 Flash / Hydrogen）或任意 OpenAI 兼容端点；断网或切换离线模式自动使用本地 `Qwen3.5-2B-UD-Q5_K_XL`（~22 ms TTFT，>220 tok/s）。

### 2. Agent Loop、知识库、记忆与性格定制
- **三层人格记忆**：短期滑动窗口 + 长期结构化事实/偏好自动提取 + 情景摘要，支持多用户严格隔离与前端可视化管理。
- **混合检索知识库（RAG）**：支持 PDF / DOCX / Markdown / TXT / URL 上传，后台切块并采用向量 + BM25 混合召回。
- **可扩展工具体系**：内置实时天气（Open-Meteo）、联网搜索、Python 沙箱计算、DAG 多步编排、HTTP Webhook、MCP Server 动态加载与 Python 插件热重载；高危操作支持**语音/界面双重确认**。

### 3. 具身智能与物联网控制（AIRE Embodied）
- **0 ms 极速家居直通**：诸如“打开客厅灯”“关闭主卧空调”等高频确定性指令由 `FastIntentClassifier` 直接调用 Home Assistant，跳过 LLM 往返延迟。
- **11 个原生具身工具**（已接入 Agent Loop 与安全确认机制）：
  - **Home Assistant**：`ha_search_entities`、`ha_get_state`、`ha_call_service`
  - **本地 MQTT**：`mqtt_publish`
  - **MentorPi 机器人 (ROS2 / ROSBridge)**：`robot_status`、`robot_list_maps`、`robot_set_mode`、`robot_move`（有界 0–2m 闭环）、`robot_rotate`（陀螺仪闭环）、`robot_stop`（紧急急停）、`robot_vlm_task`（基于多模态 VLM 的自主视觉巡检与寻物，支持语音随时喊停取消）。

### 4. 统一硬件边缘网关 (`/ws/edge`)
- 完全兼容原 `air_engine.common.protocol`（`session.update` / `input_audio_buffer.*` / `input_text_buffer.commit` / `client.interrupt`）。
- 硬件端脚本（`scripts/pc_voice_loop.py`、`scripts/pc_enroll_speaker.py`、`scripts/robot_cli.py`、`scripts/robot_vla_cli.py`）开箱直连统一 AIRE 后端，支持边缘端文本播报（Sherpa-ONNX TTS）或由中央大脑下发 Qwen3-TTS 克隆音色流式音频（`return_audio: true`）。

---

## 显存占用参考（RTX 4070 SUPER 12 GB）

| 服务 | 端口 | 模型 / 引擎 | 显存占用 | 延迟 |
| --- | --- | --- | --- | --- |
| **ASR** | `:8101` | Qwen3-ASR-0.6B (INT8 + CUDA Graph) | ~2.0 GB | ~70 ms |
| **TTS** | `:8102` | Qwen3-TTS-0.6B (GGML Q8_0+Q8_0 FA) | ~3.5 GB | TTFA ~80 ms |
| **Offline LLM** | `:8104` | Qwen3.5-2B-UD-Q5_K_XL (llama.cpp CUDA) | ~1.8 GB | TTFT ~22 ms |
| **TurnGate** | `:8103` | Smart Turn v3.2 + ERes2Net + Qwen3.5-2B 语义 | **0 MiB (CPU)** | ~17–35 ms |
| **AIRE Backend** | `:8000` | FastAPI + Web SPA + `/ws/voice` + `/ws/edge` | **0 MiB (CPU)** | — |
| **总计** | — | — | **~7.6 / 12.3 GB** | 剩余 ~4.7 GB 余量 |

---

## 快速开始

### 1. 环境配置
复制环境变量模板并按需修改路径与密钥：

```bash
cp .env.example .env
```

主要路径环境变量：
- `AIRE_DATA_ROOT`：数据库、知识库上传、语音缓存与声纹档案目录（默认 `./runtime`）
- `AIRE_MODELS_ROOT`：本地模型权重目录（默认 `./models`，需包含 `Qwen3-ASR-0.6B`、`Qwen3-TTS-12Hz-0.6B-Base`、`Qwen3.5-2B-GGUF`、`smart-turn-v3/smart-turn-v3.2-cpu.onnx`、`sherpa-onnx/speaker_eres2net_zh.onnx`）

### 2. 安装依赖与构建前端

```bash
# Backend + TurnGate + Embodied
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt

# Frontend
cd frontend && npm install && npm run build && cd ..
```

> ASR (`:8101`)、TTS (`:8102`) 与本地 `llama.cpp` (`:8104`) 均支持独立虚拟环境，详见 `scripts/start_all.sh` 与 `services/` 目录。

### 3. 一键启动全套服务

```bash
./scripts/start_all.sh
```

启动完成后访问 `http://127.0.0.1:8000`（如在远程 GPU 服务器部署，可在本地运行 `AIRE_REMOTE_HOST=user@gpu-host ./connect.sh` 建立 SSH 隧道并自动打开浏览器）。

### 4. 连接硬件语音端 / 机器人 CLI

```bash
# 硬件麦克风全双工语音循环（默认连接 ws://127.0.0.1:8000/ws/edge；需在 .env 配置 SHERPA_ONNX_* 模型路径）
python scripts/pc_voice_loop.py --wake-mode always --asr sherpa-onnx --vad silero

# 命令行录制边缘声纹档案（可选 --server-url http://127.0.0.1:8000 同步上传至 TurnGate）
python scripts/pc_enroll_speaker.py

# MentorPi 机器人直控与 VLA 视觉寻物 CLI（默认读取 .env 中的 AIR_ROBOT_ROSBRIDGE_URL，也可传入 --url）
python scripts/robot_cli.py status
python scripts/robot_vla_cli.py "去客厅看看有没有蓝色水杯"
```

### 5. 运行自动化测试

```bash
./scripts/run_tests.sh
```

---

## 目录结构

```text
AIRE/
├── air_engine/          # 边缘音频/唤醒/声纹、统一协议、Home Assistant / MQTT / MentorPi ROS2 & VLA 引擎
├── backend/             # AIRE 中央大脑 FastAPI 服务（认证、对话、RAG 知识库、记忆、人格、工具、具身与双网关）
│   └── app/
│       ├── agent/       # 云/端双模 Agent Loop（GCP Vertex AI / OpenAI 兼容 / Qwen3.5-2B）
│       ├── embodied/    # 0ms 极速家居直通 + 11 个 HA / MQTT / Robot 工具注册
│       ├── voice/       # /ws/voice 全双工 Web 会话 + /ws/edge 硬件协议网关
│       ├── kb/          # 混合检索知识库
│       ├── memory/      # 三层长期记忆
│       ├── persona/     # 性格与 3 秒音色克隆管理
│       └── tools/       # 内置工具、DAG、MCP 与 Python 插件热加载
├── frontend/            # React + TypeScript + Vite 全双工 Web 工作台（含声纹注册与具身配置面板）
├── services/
│   ├── asr_service/     # :8101 Qwen3-ASR-0.6B INT8 + CUDA Graph
│   ├── tts_service/     # :8102 Qwen3-TTS-0.6B GGML Q8_0 流式音色克隆
│   ├── turn_service/    # :8103 CPU TurnGate (Smart Turn v3.2 + ERes2Net 声纹 + 语义裁判)
│   ├── llm_service/     # :8104 Qwen3.5-2B-UD-Q5_K_XL llama.cpp CUDA
│   └── jev_service/     # 可选旧版 Social-Jev TensorRT 引擎
├── scripts/             # 启动/停止、测试、硬件循环、声纹录入、机器人 CLI 与基准脚本
└── tests/               # 完整单元测试与融合集成测试套件
```

## License

MIT
