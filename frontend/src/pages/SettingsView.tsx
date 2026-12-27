import React, { useEffect, useRef, useState } from "react";
import { Activity, Bot, Fingerprint, Key, Mic, RefreshCw, Save, Shield, Square, Trash2, Upload, UserPlus, Users } from "lucide-react";
import { apiFetch, UserInfo } from "../api/client";

interface Props {
  user: UserInfo;
  onUserUpdated: (user: UserInfo) => void;
}

export const SettingsView: React.FC<Props> = ({ user, onUserUpdated }) => {
  const [health, setHealth] = useState<Record<string, any>>({});
  const [msg, setMsg] = useState("");
  const [testResult, setTestResult] = useState<{ ok: boolean; text: string } | null>(null);
  const [testingLlm, setTestingLlm] = useState(false);

  // Speaker voiceprint state
  const [spkStatus, setSpkStatus] = useState<{
    available: boolean;
    enrolled: boolean;
    mode: "off" | "enrolled" | "dynamic";
    threshold: number;
    model?: string;
  }>({ available: false, enrolled: false, mode: "off", threshold: 0.48 });
  const [recordingSpk, setRecordingSpk] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recChunksRef = useRef<Blob[]>([]);

  // Personal LLM override
  const [uBaseUrl, setUBaseUrl] = useState(user.llm_config?.base_url || "");
  const [uApiKey, setUApiKey] = useState("");
  const [uFastModel, setUFastModel] = useState(user.llm_config?.fast_model || "");
  const [uStrongModel, setUStrongModel] = useState(user.llm_config?.strong_model || "");
  const [uEmbMode, setUEmbMode] = useState(user.llm_config?.embedding_mode || "");
  const [uSearchProvider, setUSearchProvider] = useState(user.llm_config?.search_provider || "");
  const [uSearchKey, setUSearchKey] = useState("");

  // Admin state
  const [regMode, setRegMode] = useState("open");
  const [gLlm, setGLlm] = useState<Record<string, any>>({});
  const [endpoints, setEndpoints] = useState<Record<string, string>>({});
  const [embodied, setEmbodied] = useState<Record<string, any>>({});
  const [users, setUsers] = useState<UserInfo[]>([]);
  const [invites, setInvites] = useState<any[]>([]);
  const [newUsername, setNewUsername] = useState("");
  const [newPassword, setNewPassword] = useState("");

  const loadHealth = async () => {
    try {
      const r = await apiFetch<{ services: Record<string, any> }>("/api/system/models-health");
      setHealth(r.services);
    } catch {
      // ignore
    }
  };

  const loadSpeaker = async () => {
    try {
      const r = await apiFetch<any>("/api/speaker/status");
      setSpkStatus({
        available: Boolean(r.available),
        enrolled: Boolean(r.enrolled),
        mode: r.mode || "off",
        threshold: Number(r.threshold ?? 0.48),
        model: r.model || "",
      });
    } catch {
      // ignore
    }
  };

  const loadAdmin = async () => {
    if (user.role !== "admin") return;
    const [s, u] = await Promise.all([
      apiFetch<any>("/api/admin/settings"),
      apiFetch<{ users: UserInfo[]; invites: any[] }>("/api/admin/users"),
    ]);
    setRegMode(s.registration_mode);
    setGLlm(s.global_llm || {});
    setEndpoints(s.model_endpoints || {});
    setEmbodied(s.embodied_config || {});
    setUsers(u.users);
    setInvites(u.invites);
  };

  useEffect(() => {
    loadHealth();
    loadSpeaker();
    loadAdmin();
  }, []);

  const uploadSpeakerAudio = async (blob: Blob, filename = "speaker.webm") => {
    const fd = new FormData();
    fd.append("file", blob, filename);
    const resp = await fetch("/api/speaker/enroll", {
      method: "POST",
      credentials: "include",
      body: fd,
    });
    if (!resp.ok) {
      const txt = await resp.text();
      setMsg(`声纹注册失败：${txt.slice(0, 180)}`);
      return;
    }
    const r = await resp.json();
    setMsg(`主人声纹注册成功（维度 ${r.dim}，时长 ${r.duration_s}s，耗时 ${r.latency_ms}ms）`);
    loadSpeaker();
  };

  const toggleSpeakerRecord = async () => {
    if (recordingSpk) {
      recorderRef.current?.stop();
      setRecordingSpk(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      recChunksRef.current = [];
      rec.ondataavailable = (ev) => {
        if (ev.data.size > 0) recChunksRef.current.push(ev.data);
      };
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(recChunksRef.current, { type: rec.mimeType || "audio/webm" });
        await uploadSpeakerAudio(blob, "voiceprint.webm");
      };
      recorderRef.current = rec;
      rec.start();
      setRecordingSpk(true);
      setMsg("正在录音：请自然朗读 3–6 秒中文句子，然后点击「停止并注册」...");
    } catch (err: any) {
      setMsg(`无法打开麦克风：${err?.message || String(err)}`);
    }
  };

  const saveSpeakerMode = async (mode: "off" | "enrolled" | "dynamic", threshold: number) => {
    setSpkStatus((prev) => ({ ...prev, mode, threshold }));
    await apiFetch("/api/speaker/mode", {
      method: "PUT",
      body: JSON.stringify({ speaker_verify_mode: mode, speaker_threshold: threshold }),
    });
    setMsg(`声纹门控已更新为：${mode}（阈值 ${threshold}）`);
  };

  const deleteSpeaker = async () => {
    await apiFetch("/api/speaker/enroll", { method: "DELETE" });
    setMsg("已清除已注册的主人声纹");
    loadSpeaker();
  };

  const savePersonal = async (e: React.FormEvent) => {
    e.preventDefault();
    const res = await apiFetch<{ user: UserInfo }>("/api/settings/user-llm", {
      method: "PUT",
      body: JSON.stringify({
        base_url: uBaseUrl,
        api_key: uApiKey,
        fast_model: uFastModel,
        strong_model: uStrongModel,
        embedding_mode: uEmbMode,
        search_provider: uSearchProvider,
        search_api_key: uSearchKey,
      }),
    });
    setUApiKey("");
    setUSearchKey("");
    onUserUpdated(res.user);
    setMsg("个人模型与搜索配置已保存");
  };

  const saveAdmin = async (e: React.FormEvent) => {
    e.preventDefault();
    setTestResult(null);
    await apiFetch("/api/admin/settings", {
      method: "PUT",
      body: JSON.stringify({
        registration_mode: regMode,
        global_llm: gLlm,
        model_endpoints: endpoints,
        embodied_config: embodied,
      }),
    });
    setMsg("管理员全局配置（含 LLM 与具身家居/机器人参数）已更新");
    loadAdmin();
  };

  const testAdminLlm = async (target: "cloud" | "local" = "cloud") => {
    setTestingLlm(true);
    setTestResult(null);
    try {
      const r = await apiFetch<any>(`/api/admin/test-llm?target=${target}`, { method: "POST" });
      setTestResult({
        ok: true,
        text: `连通成功 [${r.provider}] 模型=${r.model} · 首字 TTFT=${r.ttft_ms}ms · 回复="${r.reply}"`,
      });
    } catch (err: any) {
      setTestResult({ ok: false, text: `连通失败：${err?.message || String(err)}` });
    } finally {
      setTestingLlm(false);
    }
  };

  const generateInvite = async () => {
    await apiFetch("/api/admin/invites", { method: "POST" });
    loadAdmin();
  };

  const createUser = async (e: React.FormEvent) => {
    e.preventDefault();
    await apiFetch("/api/admin/users", {
      method: "POST",
      body: JSON.stringify({ username: newUsername, password: newPassword, role: "user" }),
    });
    setNewUsername("");
    setNewPassword("");
    loadAdmin();
  };

  return (
    <div className="h-full overflow-y-auto p-6 space-y-6 max-w-5xl mx-auto">
      <div className="flex items-center justify-between border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-lg font-semibold text-white">AIRE 系统设置 · 声纹门控 · 具身服务状态</h1>
          <p className="text-xs text-slate-400">
            当前账号：{user.display_name} ({user.username}) · 角色：{user.role === "admin" ? "系统管理员" : "普通用户"}
          </p>
        </div>
        <button
          onClick={() => {
            loadHealth();
            loadSpeaker();
          }}
          className="px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 flex items-center gap-1.5"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          刷新引擎状态
        </button>
      </div>

      {msg && (
        <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/30 px-4 py-2.5 text-xs text-emerald-200">
          {msg}
        </div>
      )}

      {/* Local Model Services Health */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
        {(["asr", "tts", "jev", "local_llm"] as const).map((k) => {
          const item = health[k] || { status: "checking" };
          const ok = item.status === "ok";
          const label =
            k === "asr"
              ? "0.6B ASR"
              : k === "tts"
              ? "0.6B TTS (克隆)"
              : k === "jev"
              ? "TurnGate (声纹+语调)"
              : "2B 离线 LLM";
          return (
            <div key={k} className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase text-slate-200 flex items-center gap-1.5">
                  <Activity className={`w-3.5 h-3.5 ${ok ? "text-emerald-400" : "text-rose-400"}`} />
                  {label}
                </span>
                <span
                  className={`px-2 py-0.5 rounded-full text-[10px] ${
                    ok ? "bg-emerald-500/20 text-emerald-300" : "bg-rose-500/20 text-rose-300"
                  }`}
                >
                  {item.status}
                </span>
              </div>
              <div className="text-[11px] font-mono text-slate-400 truncate">{item.model || "--"}</div>
              {item.engine && (
                <div className="text-[10px] font-mono text-emerald-300/90 truncate">{item.engine}</div>
              )}
              <div className="text-[11px] text-cyan-300 font-mono">
                VRAM: {typeof item.vram_allocated_mb === "number" ? `${item.vram_allocated_mb} MB` : "--"}
              </div>
            </div>
          );
        })}
      </div>

      {/* AIRE Acoustic Speaker Verification Card */}
      <div className="rounded-2xl border border-cyan-500/30 bg-cyan-500/5 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-cyan-200 flex items-center gap-2">
            <Fingerprint className="w-4 h-4 text-cyan-400" />
            AIRE 声纹身份锁定（ERes2Net CPU ONNX · 0 显存防旁人/电视误唤醒）
          </h2>
          <span
            className={`px-2.5 py-0.5 rounded-full text-[11px] ${
              spkStatus.enrolled
                ? "bg-emerald-500/20 text-emerald-300"
                : spkStatus.available
                ? "bg-slate-800 text-slate-300"
                : "bg-rose-500/20 text-rose-300"
            }`}
          >
            {spkStatus.enrolled ? "已注册主人声纹" : spkStatus.available ? "引擎就绪 · 未注册" : "声纹模型未加载"}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
          <div>
            <label className="block text-slate-400 mb-1">声纹门控策略</label>
            <select
              value={spkStatus.mode}
              onChange={(e) => saveSpeakerMode(e.target.value as any, spkStatus.threshold)}
              className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
            >
              <option value="off">关闭（接受所有说话人）</option>
              <option value="enrolled">仅限已注册主人声纹（推荐家庭/多人环境）</option>
              <option value="dynamic">动态锁定本次会话首位说话人（无需提前注册）</option>
            </select>
          </div>
          <div>
            <label className="block text-slate-400 mb-1">
              声纹匹配阈值：{spkStatus.threshold.toFixed(2)}（越高越严格，推荐 0.45–0.55）
            </label>
            <input
              type="range"
              min="0.30"
              max="0.75"
              step="0.02"
              value={spkStatus.threshold}
              onChange={(e) => setSpkStatus({ ...spkStatus, threshold: Number(e.target.value) })}
              onMouseUp={() => saveSpeakerMode(spkStatus.mode, spkStatus.threshold)}
              className="w-full accent-cyan-400 mt-2"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            disabled={!spkStatus.available}
            onClick={toggleSpeakerRecord}
            className={`px-3.5 py-2 rounded-xl flex items-center gap-1.5 font-medium transition disabled:opacity-40 ${
              recordingSpk
                ? "bg-rose-600 hover:bg-rose-500 text-white"
                : "bg-cyan-600 hover:bg-cyan-500 text-white"
            }`}
          >
            {recordingSpk ? <Square className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
            {recordingSpk ? "停止并注册声纹" : "录音注册主人声纹 (3-6秒)"}
          </button>

          <label className="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 cursor-pointer flex items-center gap-1.5">
            <Upload className="w-3.5 h-3.5" />
            上传音频注册
            <input
              type="file"
              accept="audio/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) uploadSpeakerAudio(f, f.name);
              }}
            />
          </label>

          {spkStatus.enrolled && (
            <button
              type="button"
              onClick={deleteSpeaker}
              className="px-3 py-2 rounded-xl bg-slate-900 border border-slate-800 hover:border-rose-500/40 text-rose-300 flex items-center gap-1.5"
            >
              <Trash2 className="w-3.5 h-3.5" />
              清除声纹
            </button>
          )}
        </div>
      </div>

      {/* Personal Cloud LLM override */}
      <form onSubmit={savePersonal} className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 space-y-4">
        <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
          <Key className="w-4 h-4 text-indigo-400" />
          个人云端 LLM / 向量 / 搜索配置（留空则继承管理员全局配置）
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
          <div>
            <label className="block text-slate-400 mb-1">OpenAI-Compatible / Vertex AI Base URL</label>
            <input
              value={uBaseUrl}
              onChange={(e) => setUBaseUrl(e.target.value)}
              placeholder="例如 https://api.openai.com/v1 或 GCP Vertex AI 端点"
              className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
            />
          </div>
          <div>
            <label className="block text-slate-400 mb-1">
              API Key {user.llm_config?.has_api_key && `（已保存: ${user.llm_config.api_key_masked}）`}
            </label>
            <input
              type="password"
              value={uApiKey}
              onChange={(e) => setUApiKey(e.target.value)}
              placeholder="留空保持不变"
              className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
            />
          </div>
          <div>
            <label className="block text-slate-400 mb-1">快响应对话模型（FAST_CHAT）</label>
            <input
              value={uFastModel}
              onChange={(e) => setUFastModel(e.target.value)}
              placeholder="例如 gemini-3-flash-preview / gpt-4o-mini"
              className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
            />
          </div>
          <div>
            <label className="block text-slate-400 mb-1">强推理编排模型（AGENT_TOOL / KB_QUERY）</label>
            <input
              value={uStrongModel}
              onChange={(e) => setUStrongModel(e.target.value)}
              placeholder="例如 gemini-4-hydrogen / gpt-4o"
              className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
            />
          </div>
          <div>
            <label className="block text-slate-400 mb-1">知识库 Embedding 模式</label>
            <select
              value={uEmbMode}
              onChange={(e) => setUEmbMode(e.target.value)}
              className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
            >
              <option value="">继承全局默认</option>
              <option value="local_cpu">本机 CPU bge-small-zh（免费，零 GPU 显存）</option>
              <option value="cloud">云端兼容 Embedding API</option>
            </select>
          </div>
          <div>
            <label className="block text-slate-400 mb-1">联网搜索引擎</label>
            <div className="flex gap-2">
              <select
                value={uSearchProvider}
                onChange={(e) => setUSearchProvider(e.target.value)}
                className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
              >
                <option value="">默认 (免 Key 多源级联)</option>
                <option value="ddgs">免 Key 多源级联</option>
                <option value="tavily">Tavily API</option>
                <option value="brave">Brave Search API</option>
              </select>
              <input
                type="password"
                value={uSearchKey}
                onChange={(e) => setUSearchKey(e.target.value)}
                placeholder="Tavily/Brave Key (可选)"
                className="flex-1 rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
              />
            </div>
          </div>
        </div>
        <div className="flex justify-end">
          <button
            type="submit"
            className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs flex items-center gap-1.5"
          >
            <Save className="w-3.5 h-3.5" />
            保存个人配置
          </button>
        </div>
      </form>

      {/* Admin Only Section */}
      {user.role === "admin" && (
        <div className="space-y-6">
          <form onSubmit={saveAdmin} className="rounded-2xl border border-amber-500/30 bg-amber-500/5 p-5 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-amber-200 flex items-center gap-2">
                <Shield className="w-4 h-4 text-amber-400" />
                管理员全局配置（云端 / 离线 LLM、具身家居机器人与注册策略）
              </h2>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() =>
                    setGLlm({
                      ...gLlm,
                      base_url: "https://aiplatform.googleapis.com/v1/publishers/google",
                      fast_model: "gemini-3-flash-preview",
                      strong_model: "gemini-4-hydrogen",
                    })
                  }
                  className="px-3 py-1 rounded-lg bg-cyan-600/20 border border-cyan-400/40 text-cyan-200 hover:bg-cyan-600/40 text-[11px]"
                >
                  填入 Vertex AI Express 模板
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
              <div>
                <label className="block text-slate-400 mb-1">对话大模型运行模式（切换不丢失云端 Key）</label>
                <select
                  value={gLlm.llm_mode || "auto"}
                  onChange={(e) => setGLlm({ ...gLlm, llm_mode: e.target.value })}
                  className="w-full rounded-xl bg-slate-950 border border-emerald-500/40 px-3 py-2 text-emerald-200"
                >
                  <option value="auto">🔄 智能模式：云端优先，断网/限流自动切本地 Qwen3.5-2B</option>
                  <option value="local">⚡ 纯离线模式：全程本地 Qwen3.5-2B（完全不联网）</option>
                  <option value="cloud">☁️ 仅云端模式：固定使用云端 API</option>
                </select>
              </div>
              <div>
                <label className="block text-slate-400 mb-1">新用户注册策略</label>
                <select
                  value={regMode}
                  onChange={(e) => setRegMode(e.target.value)}
                  className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
                >
                  <option value="open">开放自助注册</option>
                  <option value="invite">仅限邀请码注册</option>
                  <option value="admin_only">仅管理员手动创建账号</option>
                </select>
              </div>
              <div>
                <label className="block text-slate-400 mb-1">全局云端 Base URL</label>
                <input
                  value={gLlm.base_url || ""}
                  onChange={(e) => setGLlm({ ...gLlm, base_url: e.target.value })}
                  placeholder="https://aiplatform.googleapis.com/v1/projects/<PROJECT>/locations/global/publishers/google"
                  className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
                />
              </div>
              <div>
                <label className="block text-slate-400 mb-1">
                  全局云端 API Key {gLlm.has_api_key && `(${gLlm.api_key_masked})`}
                </label>
                <input
                  type="password"
                  value={gLlm.api_key || ""}
                  onChange={(e) => setGLlm({ ...gLlm, api_key: e.target.value })}
                  placeholder="留空保持不变（支持 API Key / SA JSON / ADC）"
                  className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
                />
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-slate-400 mb-1">全局 Fast 模型</label>
                  <input
                    value={gLlm.fast_model || ""}
                    onChange={(e) => setGLlm({ ...gLlm, fast_model: e.target.value })}
                    className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
                  />
                </div>
                <div>
                  <label className="block text-slate-400 mb-1">全局 Strong 模型</label>
                  <input
                    value={gLlm.strong_model || ""}
                    onChange={(e) => setGLlm({ ...gLlm, strong_model: e.target.value })}
                    className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
                  />
                </div>
              </div>
              <div>
                <label className="block text-slate-400 mb-1">本地离线模型名称（llama.cpp）</label>
                <input
                  value={gLlm.local_llm_model || "qwen3.5-2b-offline"}
                  onChange={(e) => setGLlm({ ...gLlm, local_llm_model: e.target.value })}
                  className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 font-mono text-emerald-200"
                />
              </div>
            </div>

            {/* Embodied: Home Assistant + MQTT + MentorPi Robot */}
            <div className="pt-3 border-t border-slate-800 space-y-3">
              <div className="text-xs font-semibold text-cyan-200 flex items-center gap-1.5">
                <Bot className="w-4 h-4 text-cyan-400" />
                具身与物联网连接（Home Assistant 0ms 快控 · MQTT · MentorPi ROSBridge 机器人）
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                <div>
                  <label className="block text-slate-400 mb-1">Home Assistant URL</label>
                  <input
                    value={embodied.home_assistant_url || ""}
                    onChange={(e) => setEmbodied({ ...embodied, home_assistant_url: e.target.value })}
                    placeholder="http://192.168.1.10:8123"
                    className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white font-mono"
                  />
                </div>
                <div>
                  <label className="block text-slate-400 mb-1">
                    Home Assistant Token {embodied.has_home_assistant_token && `(${embodied.home_assistant_token_masked})`}
                  </label>
                  <input
                    type="password"
                    value={embodied.home_assistant_token || ""}
                    onChange={(e) => setEmbodied({ ...embodied, home_assistant_token: e.target.value })}
                    placeholder="留空保持不变"
                    className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
                  />
                </div>
                <div>
                  <label className="block text-slate-400 mb-1">机器人 ROSBridge WebSocket URL</label>
                  <input
                    value={embodied.robot_rosbridge_url || ""}
                    onChange={(e) => setEmbodied({ ...embodied, robot_rosbridge_url: e.target.value })}
                    placeholder="ws://192.168.1.50:9090"
                    className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white font-mono"
                  />
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-slate-400 mb-1">MQTT Host</label>
                    <input
                      value={embodied.mqtt_host || ""}
                      onChange={(e) => setEmbodied({ ...embodied, mqtt_host: e.target.value })}
                      placeholder="127.0.0.1"
                      className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white font-mono"
                    />
                  </div>
                  <div>
                    <label className="block text-slate-400 mb-1">MQTT Port</label>
                    <input
                      type="number"
                      value={embodied.mqtt_port || 1883}
                      onChange={(e) => setEmbodied({ ...embodied, mqtt_port: Number(e.target.value) })}
                      className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white font-mono"
                    />
                  </div>
                </div>
                <div className="md:col-span-2">
                  <label className="block text-slate-400 mb-1">
                    Home Assistant 区域实体映射 JSON（可选，用于 0ms 直控，如 {"{\"客厅:light\":\"light.living_room\"}"}）
                  </label>
                  <input
                    value={
                      typeof embodied.ha_area_entity_map === "string"
                        ? embodied.ha_area_entity_map
                        : JSON.stringify(embodied.ha_area_entity_map || {})
                    }
                    onChange={(e) => setEmbodied({ ...embodied, ha_area_entity_map: e.target.value })}
                    className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-cyan-200 font-mono"
                  />
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-4 gap-2 text-xs pt-2 border-t border-slate-800">
              {(["asr_url", "tts_url", "jev_url", "local_llm_url"] as const).map((k) => (
                <div key={k}>
                  <label className="block text-slate-400 mb-1 uppercase">{k === "jev_url" ? "TURNGATE_URL" : k}</label>
                  <input
                    value={endpoints[k] || ""}
                    onChange={(e) => setEndpoints({ ...endpoints, [k]: e.target.value })}
                    className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-1.5 font-mono text-cyan-200"
                  />
                </div>
              ))}
            </div>

            {testResult && (
              <div
                className={`rounded-xl px-3.5 py-2 text-xs border ${
                  testResult.ok
                    ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-200"
                    : "bg-rose-500/10 border-rose-500/30 text-rose-200"
                }`}
              >
                {testResult.text}
              </div>
            )}

            <div className="flex flex-wrap justify-end gap-2">
              <button
                type="button"
                disabled={testingLlm}
                onClick={() => testAdminLlm("local")}
                className="px-4 py-2 rounded-xl bg-emerald-950/70 hover:bg-emerald-900/70 disabled:opacity-50 text-emerald-200 text-xs font-medium border border-emerald-500/40"
              >
                {testingLlm ? "测试中..." : "测试离线 Qwen3.5-2B"}
              </button>
              <button
                type="button"
                disabled={testingLlm}
                onClick={() => testAdminLlm("cloud")}
                className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-cyan-200 text-xs font-medium border border-cyan-500/30"
              >
                {testingLlm ? "测试中..." : "测试云端 API 连通性"}
              </button>
              <button
                type="submit"
                className="px-4 py-2 rounded-xl bg-amber-600 hover:bg-amber-500 text-white text-xs font-medium"
              >
                保存全局设置
              </button>
            </div>
          </form>

          {/* Users & Invites */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                <Users className="w-4 h-4 text-cyan-400" />
                用户管理与邀请码
              </h2>
              <button
                onClick={generateInvite}
                className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs"
              >
                生成邀请码
              </button>
            </div>

            {invites.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {invites.slice(0, 8).map((ic) => (
                  <span
                    key={ic.code}
                    className={`px-2.5 py-1 rounded-lg font-mono text-xs border ${
                      ic.used
                        ? "border-slate-800 text-slate-500 line-through"
                        : "border-cyan-500/40 bg-cyan-500/10 text-cyan-200"
                    }`}
                  >
                    {ic.code}
                  </span>
                ))}
              </div>
            )}

            <form onSubmit={createUser} className="flex flex-wrap gap-2 text-xs">
              <input
                value={newUsername}
                onChange={(e) => setNewUsername(e.target.value)}
                required
                placeholder="新用户名"
                className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
              />
              <input
                type="password"
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
                required
                minLength={6}
                placeholder="初始密码 (>=6位)"
                className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-white"
              />
              <button
                type="submit"
                className="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-100 flex items-center gap-1.5"
              >
                <UserPlus className="w-3.5 h-3.5" />
                创建用户
              </button>
            </form>

            <div className="space-y-1.5">
              {users.map((u) => (
                <div
                  key={u.id}
                  className="flex items-center justify-between rounded-xl bg-slate-950 border border-slate-800 px-3.5 py-2 text-xs"
                >
                  <div>
                    <span className="font-medium text-white">{u.username}</span>
                    <span className="ml-2 px-1.5 py-0.5 rounded bg-slate-800 text-[10px] text-slate-300">
                      {u.role}
                    </span>
                    {!u.is_active && <span className="ml-2 text-rose-400">(已停用)</span>}
                  </div>
                  {u.id !== user.id && (
                    <button
                      onClick={async () => {
                        await apiFetch(`/api/admin/users/${u.id}/toggle`, { method: "PATCH" });
                        loadAdmin();
                      }}
                      className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300"
                    >
                      {u.is_active ? "停用" : "启用"}
                    </button>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
