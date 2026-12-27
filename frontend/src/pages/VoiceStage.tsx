import React, { useEffect, useRef, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Hand,
  Mic,
  MicOff,
  Paperclip,
  Phone,
  PhoneOff,
  Send,
  ShieldAlert,
  Volume2,
  VolumeX,
  Wrench,
  XCircle,
} from "lucide-react";
import { apiFetch, PersonaItem } from "../api/client";
import { DuplexAudioEngine } from "../audio/duplexAudioEngine";
import { JevDebugDrawer, JevEvent, LatencySnapshot } from "../components/JevDebugDrawer";

export interface ChatBubble {
  id: string;
  role: "user" | "assistant" | "notice";
  content: string;
  route?: string;
  model?: string;
  tools?: Array<{ id: string; name: string; status: string; arguments?: any; result?: string; latency_ms?: number }>;
  cancelled?: boolean;
}

interface PendingConfirm {
  confirm_id: string;
  tool_name: string;
  arguments: Record<string, any>;
  description: string;
}

interface Props {
  personas: PersonaItem[];
  activePersona: PersonaItem | null;
  conversationId: string | null;
  initialMessages: ChatBubble[];
  onSwitchPersona: (personaId: string) => void;
  onConversationReady: (convId: string) => void;
}

const STATE_LABEL: Record<string, { label: string; color: string }> = {
  IDLE: { label: "待命 · 随时开口", color: "text-slate-400" },
  LISTENING: { label: "正在倾听...", color: "text-cyan-300" },
  PRELISTENING: { label: "预判聆听 · 投机预热中...", color: "text-violet-300" },
  EVALUATING: { label: "话轮与意图判定...", color: "text-indigo-300" },
  THINKING: { label: "思考 / 编排中...", color: "text-amber-300" },
  SPEAKING: { label: "播报中 · 可随时插话", color: "text-emerald-300" },
};

export const VoiceStage: React.FC<Props> = ({
  personas,
  activePersona,
  conversationId,
  initialMessages,
  onSwitchPersona,
  onConversationReady,
}) => {
  const [connected, setConnected] = useState(false);
  const [callActive, setCallActive] = useState(false);
  const [muted, setMuted] = useState(false);
  const [voiceReplyEnabled, setVoiceReplyEnabled] = useState(true);
  const [sessionState, setSessionState] = useState("IDLE");
  const [micRms, setMicRms] = useState(0);
  const [spkRms, setSpkRms] = useState(0);

  const [messages, setMessages] = useState<ChatBubble[]>(initialMessages);
  const [partialCaption, setPartialCaption] = useState("");
  const [inputText, setInputText] = useState("");
  const [attachments, setAttachments] = useState<Array<{ name: string; text: string }>>([]);
  const [pendingConfirms, setPendingConfirms] = useState<PendingConfirm[]>([]);
  const [activeTasks, setActiveTasks] = useState<Array<{ task_id: string; query?: string }>>([]);
  const [errorBanner, setErrorBanner] = useState("");

  const [debugOpen, setDebugOpen] = useState(false);
  const [jevEvents, setJevEvents] = useState<JevEvent[]>([]);
  const [latency, setLatency] = useState<LatencySnapshot | null>(null);
  const [audioInputs, setAudioInputs] = useState<MediaDeviceInfo[]>([]);
  const [selectedMicId, setSelectedMicId] = useState<string>("");
  const [llmMode, setLlmMode] = useState<"cloud" | "auto" | "local">("auto");

  const engineRef = useRef<DuplexAudioEngine | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const syncedConvIdRef = useRef<string | null>(null);
  const syncedPersonaIdRef = useRef<string | null>(null);
  const onConversationReadyRef = useRef(onConversationReady);
  onConversationReadyRef.current = onConversationReady;

  const refreshMicDevices = async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devs = await navigator.mediaDevices.enumerateDevices();
      const mics = devs.filter((d) => d.kind === "audioinput" && Boolean(d.deviceId));
      setAudioInputs(mics);
      setSelectedMicId((prev) =>
        prev && mics.some((m) => m.deviceId === prev) ? prev : mics[0]?.deviceId || ""
      );
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    refreshMicDevices();
    navigator.mediaDevices?.addEventListener?.("devicechange", refreshMicDevices);
    apiFetch<{ llm_mode: "cloud" | "auto" | "local" }>("/api/settings/llm-mode")
      .then((r) => {
        if (r.llm_mode) setLlmMode(r.llm_mode);
      })
      .catch(() => {});
    return () => {
      navigator.mediaDevices?.removeEventListener?.("devicechange", refreshMicDevices);
    };
  }, []);

  const switchLlmMode = async (mode: "cloud" | "auto" | "local") => {
    setLlmMode(mode);
    try {
      await apiFetch("/api/settings/llm-mode", {
        method: "PUT",
        body: JSON.stringify({ llm_mode: mode }),
      });
    } catch (err: any) {
      setErrorBanner(err?.message || "切换模型模式失败");
    }
  };

  useEffect(() => {
    setMessages(initialMessages);
  }, [initialMessages]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, partialCaption, pendingConfirms]);

  useEffect(() => {
    const engine = new DuplexAudioEngine({
      onConnectionChange: (isConn) => {
        setConnected(isConn);
        if (!isConn) {
          setCallActive(false);
          setMuted(false);
          setSessionState("IDLE");
        }
      },
      onCallStateChange: (active) => {
        setCallActive(active);
        if (!active) setMuted(false);
      },
      onMicLevel: (r) => setMicRms(r),
      onSpeakerLevel: (r) => setSpkRms(r),
      onError: (m) => setErrorBanner(m),
      onEvent: (ev) => {
        switch (ev.type) {
          case "session.ready":
            if (ev.conversation_id) {
              const changed = syncedConvIdRef.current !== ev.conversation_id;
              syncedConvIdRef.current = ev.conversation_id;
              if (ev.persona?.id) syncedPersonaIdRef.current = ev.persona.id;
              if (changed) onConversationReadyRef.current(ev.conversation_id);
            }
            break;
          case "state.change":
            setSessionState(ev.state || "IDLE");
            break;
          case "asr.partial":
            setPartialCaption(ev.text || "");
            break;
          case "asr.ignored":
            setPartialCaption("");
            break;
          case "asr.final":
            setPartialCaption("");
            if (ev.text) {
              setMessages((prev) => [
                ...prev,
                { id: `u_${Date.now()}_${Math.random()}`, role: "user", content: ev.text },
              ]);
            }
            break;
          case "assistant.notice":
            setMessages((prev) => [
              ...prev,
              { id: `n_${Date.now()}`, role: "notice", content: ev.text || "" },
            ]);
            break;
          case "assistant.start":
            setMessages((prev) => [
              ...prev,
              {
                id: ev.message_id,
                role: "assistant",
                content: "",
                route: ev.route,
                tools: [],
              },
            ]);
            break;
          case "assistant.delta":
            setMessages((prev) =>
              prev.map((m) => (m.id === ev.message_id ? { ...m, content: m.content + (ev.delta || "") } : m))
            );
            break;
          case "assistant.done":
            setMessages((prev) =>
              prev.map((m) =>
                m.id === ev.message_id
                  ? { ...m, content: ev.text || m.content, model: ev.model, route: ev.route, cancelled: ev.cancelled }
                  : m
              )
            );
            break;
          case "tool.start":
            setMessages((prev) => {
              const exists = prev.some((m) => m.id === ev.message_id);
              const nextTool = { id: ev.id, name: ev.name, status: "running", arguments: ev.arguments };
              if (!exists) {
                return [
                  ...prev,
                  { id: ev.message_id, role: "assistant", content: "", route: "AGENT_TOOL", tools: [nextTool] },
                ];
              }
              return prev.map((m) =>
                m.id === ev.message_id ? { ...m, tools: [...(m.tools || []), nextTool] } : m
              );
            });
            break;
          case "tool.done":
            setMessages((prev) =>
              prev.map((m) =>
                m.id === ev.message_id
                  ? {
                      ...m,
                      tools: (m.tools || []).map((t) =>
                        t.id === ev.id
                          ? { ...t, status: ev.status, result: ev.result, latency_ms: ev.latency_ms }
                          : t
                      ),
                    }
                  : m
              )
            );
            break;
          case "tool.confirm_request":
            setPendingConfirms((prev) => [
              ...prev,
              {
                confirm_id: ev.confirm_id,
                tool_name: ev.tool_name,
                arguments: ev.arguments || {},
                description: ev.description || "",
              },
            ]);
            break;
          case "tool.confirm_resolved":
            setPendingConfirms((prev) => prev.filter((c) => c.confirm_id !== ev.confirm_id));
            break;
          case "task.update":
            if (ev.status === "running") {
              setActiveTasks((prev) => [...prev.filter((t) => t.task_id !== ev.task_id), { task_id: ev.task_id, query: ev.query }]);
            } else {
              setActiveTasks((prev) => prev.filter((t) => t.task_id !== ev.task_id));
            }
            break;
          case "jev.decision":
            setJevEvents((prev) => [ev as JevEvent, ...prev].slice(0, 30));
            break;
          case "latency.metrics":
            setLatency(ev as LatencySnapshot);
            break;
          case "error":
            setErrorBanner(ev.message || "服务异常");
            break;
        }
      },
    });
    engineRef.current = engine;
    engine.connect(conversationId || undefined, activePersona?.id, voiceReplyEnabled).catch(() => {});

    return () => {
      engine.disconnect();
    };
  }, []);

  // Sync conversation or persona switch over existing WebSocket (only when actually changed!)
  useEffect(() => {
    if (conversationId !== syncedConvIdRef.current) {
      setPartialCaption("");
      setPendingConfirms([]);
      setActiveTasks([]);
      setErrorBanner("");
      engineRef.current?.flushPlayback();
      if (conversationId) {
        if (engineRef.current?.isConnected) {
          syncedConvIdRef.current = conversationId;
          if (activePersona?.id) {
            syncedPersonaIdRef.current = activePersona.id;
          }
          engineRef.current.sendJson({
            type: "session.switch_conversation",
            conversation_id: conversationId,
          });
        }
      } else {
        syncedConvIdRef.current = null;
      }
    }
  }, [conversationId]);

  useEffect(() => {
    if (engineRef.current?.isConnected && activePersona && activePersona.id !== syncedPersonaIdRef.current) {
      syncedPersonaIdRef.current = activePersona.id;
      engineRef.current.sendJson({
        type: "session.switch_persona",
        persona_id: activePersona.id,
      });
    }
  }, [activePersona?.id]);

  const toggleCall = async () => {
    setErrorBanner("");
    const eng = engineRef.current;
    if (!eng) return;
    if (callActive) {
      eng.stopVoiceCall();
      setCallActive(false);
      setMuted(false);
    } else {
      try {
        if (!eng.isConnected) {
          await eng.connect(conversationId || undefined, activePersona?.id, voiceReplyEnabled);
        }
        await eng.startVoiceCall(selectedMicId || undefined);
        setCallActive(true);
        refreshMicDevices();
      } catch (err: any) {
        setErrorBanner(err.message || "无法启动语音通话");
      }
    }
  };

  const toggleMute = () => {
    const next = !muted;
    setMuted(next);
    engineRef.current?.setMuted(next);
  };

  const toggleVoiceReply = () => {
    const next = !voiceReplyEnabled;
    setVoiceReplyEnabled(next);
    engineRef.current?.sendJson({ type: "session.set_voice_enabled", enabled: next });
    if (next) {
      engineRef.current?.ensurePlaybackReady().catch(() => {});
    }
  };

  const manualInterrupt = () => {
    engineRef.current?.flushPlayback();
    engineRef.current?.sendJson({ type: "voice.barge_in" });
  };

  const sendText = async (e: React.FormEvent) => {
    e.preventDefault();
    const content = inputText.trim();
    if (!content) return;
    const eng = engineRef.current;
    if (!eng) return;
    setErrorBanner("");
    try {
      if (!eng.isConnected) {
        await eng.connect(conversationId || undefined, activePersona?.id, voiceReplyEnabled);
      }
      if (voiceReplyEnabled) {
        await eng.ensurePlaybackReady().catch(() => {});
      }
      setMessages((prev) => [...prev, { id: `u_${Date.now()}`, role: "user", content }]);
      eng.sendJson({
        type: "text.send",
        content,
        attachments,
        speak_reply: voiceReplyEnabled,
      });
      setInputText("");
      setAttachments([]);
    } catch (err: any) {
      setErrorBanner(err?.message || "连接语音服务失败，无法发送消息");
    }
  };

  const attachLocalTextFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    try {
      const loaded: Array<{ name: string; text: string }> = [];
      for (const f of Array.from(files)) {
        const txt = await f.slice(0, 24000).text();
        loaded.push({ name: f.name, text: txt.slice(0, 6000) });
      }
      setAttachments((prev) => [...prev, ...loaded]);
    } catch (err: any) {
      setErrorBanner(`读取附件失败：${err?.message || String(err)}`);
    } finally {
      e.target.value = "";
    }
  };

  const respondConfirm = (confirmId: string, approved: boolean) => {
    engineRef.current?.sendJson({ type: "tool.confirm_response", confirm_id: confirmId, approved });
    setPendingConfirms((prev) => prev.filter((c) => c.confirm_id !== confirmId));
  };

  const orbScale = 1 + Math.min(0.45, Math.max(micRms, spkRms) * 2.8);
  const accent = activePersona?.color || "#6366f1";
  const st = STATE_LABEL[sessionState] || STATE_LABEL.IDLE;

  return (
    <div className="flex h-full overflow-hidden">
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top bar */}
        <header className="h-14 border-b border-slate-800/80 px-5 flex items-center justify-between gap-4 bg-slate-950/70 backdrop-blur">
          <div className="flex items-center gap-3 min-w-0">
            <select
              value={activePersona?.id || ""}
              onChange={(e) => onSwitchPersona(e.target.value)}
              className="rounded-xl bg-slate-900 border border-slate-800 px-3 py-1.5 text-xs font-medium text-white max-w-xs"
            >
              {personas.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.avatar} {p.name}
                </option>
              ))}
            </select>
            <span className={`text-xs flex items-center gap-1.5 ${st.color}`}>
              <span
                className={`w-2 h-2 rounded-full ${
                  connected ? "bg-emerald-400" : "bg-rose-400"
                }`}
              />
              {st.label}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <div
              className="flex items-center rounded-xl bg-slate-900 border border-slate-800 p-0.5 text-[11px]"
              title="一键切换云端与本地离线 Qwen3.5-2B 模型（下一句即时生效）"
            >
              {(
                [
                  { id: "auto", label: "智能" },
                  { id: "cloud", label: "云端" },
                  { id: "local", label: "离线 2B" },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => switchLlmMode(opt.id)}
                  className={`px-2 py-1 rounded-lg transition font-medium ${
                    llmMode === opt.id
                      ? opt.id === "local"
                        ? "bg-emerald-600/30 text-emerald-200 border border-emerald-500/40"
                        : "bg-indigo-600/30 text-indigo-200 border border-indigo-500/40"
                      : "text-slate-400 hover:text-slate-200 border border-transparent"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            {audioInputs.length > 0 && (
              <select
                value={selectedMicId}
                onChange={(e) => setSelectedMicId(e.target.value)}
                disabled={callActive}
                title="选择麦克风输入设备"
                className="rounded-xl bg-slate-900 border border-slate-800 px-2.5 py-1.5 text-xs text-slate-300 max-w-44 truncate disabled:opacity-50"
              >
                <option value="">默认麦克风</option>
                {audioInputs.map((d, idx) => (
                  <option key={d.deviceId || idx} value={d.deviceId}>
                    {d.label || `麦克风 ${idx + 1}`}
                  </option>
                ))}
              </select>
            )}
            {activeTasks.length > 0 && (
              <button
                onClick={() => engineRef.current?.sendJson({ type: "task.cancel" })}
                className="px-2.5 py-1 rounded-lg bg-amber-500/15 border border-amber-500/30 text-amber-300 text-xs flex items-center gap-1.5 animate-pulse"
              >
                <Wrench className="w-3.5 h-3.5" />
                后台编排中 ({activeTasks.length}) · 点击取消
              </button>
            )}
            <button
              onClick={() => setDebugOpen((v) => !v)}
              className={`px-3 py-1.5 rounded-xl border text-xs flex items-center gap-1.5 transition ${
                debugOpen
                  ? "bg-cyan-500/20 border-cyan-500/40 text-cyan-200"
                  : "bg-slate-900 border-slate-800 text-slate-300 hover:text-white"
              }`}
            >
              <Cpu className="w-3.5 h-3.5" />
              话轮监控
            </button>
          </div>
        </header>

        {errorBanner && (
          <div className="bg-rose-500/15 border-b border-rose-500/30 px-5 py-2 text-xs text-rose-200 flex items-center justify-between">
            <span>{errorBanner}</span>
            <button onClick={() => setErrorBanner("")} className="text-rose-300 hover:text-white">
              关闭
            </button>
          </div>
        )}

        {/* Voice Orb Hero Strip */}
        <div className="py-5 px-6 border-b border-slate-800/60 bg-[radial-gradient(ellipse_at_center,_rgba(99,102,241,0.12),_transparent_70%)] flex flex-col items-center gap-4">
          <div className="relative flex items-center justify-center h-28 w-28">
            <div
              className={`absolute inset-0 rounded-full blur-xl transition-transform duration-75 ${
                !callActive && sessionState === "IDLE" ? "orb-idle" : ""
              }`}
              style={{
                background: `radial-gradient(circle, ${accent}cc 0%, transparent 72%)`,
                transform: `scale(${orbScale})`,
              }}
            />
            <div
              className="relative h-20 w-20 rounded-full border border-white/20 flex items-center justify-center text-3xl shadow-2xl transition-transform duration-75"
              style={{
                background: `radial-gradient(circle at 30% 30%, ${accent}, #0f172a)`,
                transform: `scale(${0.96 + Math.min(0.2, Math.max(micRms, spkRms) * 1.5)})`,
              }}
            >
              {activePersona?.avatar || "🎙️"}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-center gap-2.5">
            <button
              onClick={toggleCall}
              className={`px-5 py-2.5 rounded-full text-xs font-semibold flex items-center gap-2 shadow-lg transition ${
                callActive
                  ? "bg-rose-600 hover:bg-rose-500 text-white shadow-rose-600/25"
                  : "bg-gradient-to-r from-indigo-600 to-cyan-600 hover:from-indigo-500 hover:to-cyan-500 text-white shadow-indigo-600/25"
              }`}
            >
              {callActive ? <PhoneOff className="w-4 h-4" /> : <Phone className="w-4 h-4" />}
              {callActive ? "结束全双工通话" : "开启全双工语音通话"}
            </button>

            {callActive && (
              <button
                onClick={toggleMute}
                className={`p-2.5 rounded-full border transition ${
                  muted
                    ? "bg-rose-500/20 border-rose-500/40 text-rose-300"
                    : "bg-slate-900 border-slate-700 text-slate-200 hover:bg-slate-800"
                }`}
                title={muted ? "取消静音" : "静音麦克风"}
              >
                {muted ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
              </button>
            )}

            <button
              onClick={toggleVoiceReply}
              className={`p-2.5 rounded-full border transition ${
                voiceReplyEnabled
                  ? "bg-slate-900 border-slate-700 text-emerald-300 hover:bg-slate-800"
                  : "bg-slate-900 border-slate-800 text-slate-500"
              }`}
              title={voiceReplyEnabled ? "语音播报已开启" : "已切为纯文字回复"}
            >
              {voiceReplyEnabled ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
            </button>

            {(sessionState === "SPEAKING" || sessionState === "THINKING") && (
              <button
                onClick={manualInterrupt}
                className="px-3.5 py-2 rounded-full bg-amber-500/20 border border-amber-500/40 text-amber-200 hover:bg-amber-500/30 text-xs flex items-center gap-1.5"
              >
                <Hand className="w-3.5 h-3.5" />
                立即打断
              </button>
            )}
          </div>
        </div>

        {/* Live transcript & tool cards */}
        <div ref={scrollRef} className="flex-1 overflow-y-auto px-6 py-4 space-y-4">
          {messages.length === 0 && !partialCaption && (
            <div className="text-center text-xs text-slate-500 py-10 space-y-1">
              <p>点击上方「开启全双工语音通话」直接开口对话，或者在下方输入框打字交流。</p>
              <p>播报过程中随时可自然插话打断；支持音频原生句尾识别（Smart Turn v3）、回声防自断与口头禅拒识。</p>
            </div>
          )}

          {messages.map((m) => (
            <div
              key={m.id}
              className={`flex ${
                m.role === "user" ? "justify-end" : m.role === "notice" ? "justify-center" : "justify-start"
              }`}
            >
              {m.role === "notice" ? (
                <div className="px-3 py-1 rounded-full bg-slate-800/80 text-[11px] text-slate-300 border border-slate-700/60">
                  {m.content}
                </div>
              ) : (
                <div
                  className={`max-w-2xl rounded-2xl px-4 py-3 text-sm leading-relaxed space-y-2 ${
                    m.role === "user"
                      ? "bg-indigo-600 text-white rounded-br-sm"
                      : "bg-slate-900 border border-slate-800 text-slate-100 rounded-bl-sm"
                  }`}
                >
                  {m.role === "assistant" && (m.route || m.model) && (
                    <div className="flex items-center gap-1.5 text-[10px]">
                      {m.route && (
                        <span className="px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 font-mono">{m.route}</span>
                      )}
                      {m.model && <span className="text-slate-500 font-mono">{m.model}</span>}
                      {m.cancelled && <span className="text-amber-400">(已被打断)</span>}
                    </div>
                  )}

                  {m.tools && m.tools.length > 0 && (
                    <div className="space-y-1.5">
                      {m.tools.map((t) => (
                        <details
                          key={t.id}
                          className="rounded-xl bg-slate-950/80 border border-slate-800 px-3 py-2 text-xs"
                        >
                          <summary className="cursor-pointer flex items-center justify-between text-slate-300">
                            <span className="flex items-center gap-1.5 font-mono text-cyan-300">
                              <Wrench className="w-3 h-3" />
                              {t.name}
                            </span>
                            <span
                              className={`text-[10px] ${
                                t.status === "ok"
                                  ? "text-emerald-400"
                                  : t.status === "running"
                                  ? "text-amber-300 animate-pulse"
                                  : "text-rose-400"
                              }`}
                            >
                              {t.status} {t.latency_ms ? `· ${t.latency_ms}ms` : ""}
                            </span>
                          </summary>
                          <div className="mt-2 pt-2 border-t border-slate-800 space-y-1 font-mono text-[11px] text-slate-400 overflow-x-auto">
                            {t.arguments && <div>Args: {JSON.stringify(t.arguments)}</div>}
                            {t.result && <div className="text-slate-300 whitespace-pre-wrap">{t.result.slice(0, 500)}</div>}
                          </div>
                        </details>
                      ))}
                    </div>
                  )}

                  {m.content && <div className="whitespace-pre-wrap">{m.content}</div>}
                </div>
              )}
            </div>
          ))}

          {partialCaption && (
            <div className="flex justify-end">
              <div className="max-w-xl rounded-2xl px-4 py-2.5 text-sm bg-indigo-600/40 border border-indigo-400/40 text-indigo-100 italic">
                {partialCaption} ...
              </div>
            </div>
          )}

          {/* High-Risk External Tool Confirmation Cards */}
          {pendingConfirms.map((c) => (
            <div
              key={c.confirm_id}
              className="max-w-xl mx-auto rounded-2xl border border-amber-500/40 bg-amber-500/10 p-4 space-y-3"
            >
              <div className="flex items-center gap-2 text-xs font-semibold text-amber-200">
                <ShieldAlert className="w-4 h-4 text-amber-400" />
                外部工具执行审批 · 可点击按钮或直接语音说「确认 / 取消」
              </div>
              <div className="text-xs text-slate-200 font-mono bg-slate-950/80 rounded-xl p-2.5">
                {c.tool_name}({JSON.stringify(c.arguments)})
              </div>
              <div className="flex gap-2">
                <button
                  onClick={() => respondConfirm(c.confirm_id, true)}
                  className="px-4 py-1.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs flex items-center gap-1.5"
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  确认执行
                </button>
                <button
                  onClick={() => respondConfirm(c.confirm_id, false)}
                  className="px-4 py-1.5 rounded-xl bg-rose-600/80 hover:bg-rose-600 text-white text-xs flex items-center gap-1.5"
                >
                  <XCircle className="w-3.5 h-3.5" />
                  拒绝取消
                </button>
              </div>
            </div>
          ))}
        </div>

        {/* Seamless dual-mode text + file attachment composer */}
        <form onSubmit={sendText} className="border-t border-slate-800/80 p-3.5 bg-slate-950/80">
          {attachments.length > 0 && (
            <div className="flex flex-wrap gap-1.5 mb-2">
              {attachments.map((a, idx) => (
                <span
                  key={idx}
                  className="px-2.5 py-1 rounded-lg bg-slate-800 text-[11px] text-cyan-200 flex items-center gap-1.5"
                >
                  {a.name}
                  <button
                    type="button"
                    onClick={() => setAttachments((p) => p.filter((_, i) => i !== idx))}
                    className="text-slate-400 hover:text-white"
                  >
                    ×
                  </button>
                </span>
              ))}
            </div>
          )}
          <div className="flex items-center gap-2">
            <label
              className="p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-slate-400 hover:text-white cursor-pointer"
              title="附带文本/代码片段"
            >
              <Paperclip className="w-4 h-4" />
              <input
                type="file"
                multiple
                accept=".txt,.md,.json,.py,.ts,.js,.csv,.yaml,.yml,.log"
                className="hidden"
                onChange={attachLocalTextFile}
              />
            </label>
            <input
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              placeholder="随时输入文字或贴入资料（支持与全双工语音无缝混用）..."
              className="flex-1 rounded-xl bg-slate-900 border border-slate-800 px-4 py-2.5 text-sm text-white focus:outline-none focus:border-indigo-500"
            />
            <button
              type="submit"
              className="px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm flex items-center gap-1.5"
            >
              <Send className="w-4 h-4" />
              发送
            </button>
          </div>
        </form>
      </div>

      {/* Collapsible Jev & Latency Debug Drawer */}
      <JevDebugDrawer
        open={debugOpen}
        onClose={() => setDebugOpen(false)}
        events={jevEvents}
        latency={latency}
        onClear={() => setJevEvents([])}
      />
    </div>
  );
};
