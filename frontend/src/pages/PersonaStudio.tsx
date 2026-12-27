import React, { useEffect, useRef, useState } from "react";
import { Mic, Plus, Save, Square, Trash2, Upload, Volume2 } from "lucide-react";
import { apiFetch, KBItem, PersonaItem, ToolItem } from "../api/client";

interface Props {
  personas: PersonaItem[];
  kbs: KBItem[];
  tools: ToolItem[];
  onChanged: () => void;
}

const PRESET_VOICE_LABELS: Record<string, string> = {
  preset_warm_female: "温柔女声 (默认)",
  preset_calm_male: "冷静男声 (技术)",
  preset_lively_girl: "元气女声 (活泼)",
  preset_bilingual_coach: "双语教练 (English)",
};

const extFromMime = (mime?: string): string => {
  const m = (mime || "").toLowerCase();
  if (m.includes("mp4") || m.includes("m4a") || m.includes("aac")) return "m4a";
  if (m.includes("ogg")) return "ogg";
  if (m.includes("wav")) return "wav";
  return "webm";
};

export const PersonaStudio: React.FC<Props> = ({ personas, kbs, tools, onChanged }) => {
  const [selectedId, setSelectedId] = useState<string>(personas[0]?.id || "");
  const [draft, setDraft] = useState<PersonaItem | null>(
    personas[0] ? JSON.parse(JSON.stringify(personas[0])) : null
  );
  const [fillersInput, setFillersInput] = useState<string>(
    (personas[0]?.jev_config?.fillers || []).join("\n")
  );
  const [saving, setSaving] = useState(false);
  const [banner, setBanner] = useState<{ type: "ok" | "error"; text: string } | null>(null);
  const [recording, setRecording] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);

  const loadedIdRef = useRef<string>(personas[0]?.id || "");
  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recChunksRef = useRef<Blob[]>([]);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);
  const previewUrlRef = useRef<string | null>(null);
  const unmountedRef = useRef(false);

  const showOk = (text: string) => setBanner({ type: "ok", text });
  const showErr = (text: string) => setBanner({ type: "error", text });

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      if (mediaRecRef.current && mediaRecRef.current.state !== "inactive") {
        try {
          mediaRecRef.current.stop();
        } catch {
          // ignore
        }
      }
      mediaRecRef.current = null;
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      if (previewAudioRef.current) {
        previewAudioRef.current.pause();
        previewAudioRef.current = null;
      }
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
        previewUrlRef.current = null;
      }
    };
  }, []);

  // Only re-initialize draft & fillersInput when selected persona ID actually changes
  useEffect(() => {
    if (personas.length === 0) {
      if (loadedIdRef.current !== "") {
        loadedIdRef.current = "";
        setSelectedId("");
        setDraft(null);
        setFillersInput("");
      }
      return;
    }
    const found = personas.find((p) => p.id === selectedId) || personas[0];
    if (found.id !== selectedId) {
      setSelectedId(found.id);
    }
    if (found.id !== loadedIdRef.current) {
      loadedIdRef.current = found.id;
      const cloned: PersonaItem = JSON.parse(JSON.stringify(found));
      setDraft(cloned);
      setFillersInput((cloned.jev_config?.fillers || []).join("\n"));
    }
  }, [personas, selectedId]);

  const createNew = async () => {
    setBanner(null);
    try {
      const res = await apiFetch<{ persona: PersonaItem }>("/api/personas", {
        method: "POST",
        body: JSON.stringify({
          name: "新定制性格",
          avatar: "🌟",
          color: "#8b5cf6",
          description: "自定义语音性格",
          system_prompt: "你是一个性格鲜明、口语自然的全双工语音助手。",
          traits: { conciseness: 0.65, colloquial: 0.8, humor: 0.5, proactivity: 0.6, tags: ["定制"] },
          voice_id: "preset_warm_female",
          voice_language: "Chinese",
          jev_config: { barge_in_sensitivity: 0.55, pause_patience: 0.45, fillers: ["嗯，稍等我查一下。"] },
          bound_kb_ids: [],
          allowed_tools: ["*"],
          share_user_profile_memory: true,
        }),
      });
      const created: PersonaItem = JSON.parse(JSON.stringify(res.persona));
      loadedIdRef.current = created.id;
      setSelectedId(created.id);
      setDraft(created);
      setFillersInput((created.jev_config?.fillers || []).join("\n"));
      showOk(`已创建新人设「${created.name}」`);
      onChanged();
    } catch (e: any) {
      showErr(`创建人设失败: ${e?.message || String(e)}`);
    }
  };

  const save = async () => {
    if (!draft) return;
    setSaving(true);
    setBanner(null);
    const parsedFillers = fillersInput
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
    const payload: PersonaItem = {
      ...draft,
      jev_config: {
        ...draft.jev_config,
        fillers: parsedFillers,
      },
    };
    try {
      await apiFetch(`/api/personas/${draft.id}`, {
        method: "PUT",
        body: JSON.stringify(payload),
      });
      setDraft(payload);
      setFillersInput(parsedFillers.join("\n"));
      showOk("人设已保存");
      onChanged();
    } catch (e: any) {
      showErr(`保存失败: ${e?.message || String(e)}`);
    } finally {
      setSaving(false);
    }
  };

  const remove = async () => {
    if (!draft || personas.length <= 1) return;
    if (!confirm(`确认删除人设「${draft.name}」吗？`)) return;
    setBanner(null);
    try {
      await apiFetch(`/api/personas/${draft.id}`, { method: "DELETE" });
      loadedIdRef.current = "";
      setSelectedId("");
      showOk(`已删除人设「${draft.name}」`);
      onChanged();
    } catch (e: any) {
      showErr(`删除失败: ${e?.message || String(e)}`);
    }
  };

  const uploadVoiceBlob = async (blob: Blob, filename: string) => {
    if (!draft) return;
    const targetPersonaId = draft.id;
    showOk("正在上传音色、自动转写参考文本并预缓存 Qwen3-TTS 声纹...");
    const fd = new FormData();
    fd.append("file", blob, filename);
    fd.append("ref_text", draft.voice_ref_text || "");
    try {
      const res = await apiFetch<{ persona: PersonaItem; auto_transcribed_text: string; tts_cached: boolean }>(
        `/api/personas/${targetPersonaId}/voice-clone`,
        { method: "POST", body: fd }
      );
      if (unmountedRef.current) return;
      // Merge ONLY voice fields so unsaved edits to name/prompt/traits/fillers are preserved
      setDraft((prev) =>
        prev && prev.id === targetPersonaId
          ? {
              ...prev,
              voice_id: res.persona.voice_id,
              has_custom_voice: res.persona.has_custom_voice,
              voice_ref_text: res.persona.voice_ref_text,
            }
          : prev
      );
      showOk(
        `克隆音色已就绪${res.tts_cached ? "（TTS 声纹已缓存）" : ""}！参考文本：${res.auto_transcribed_text || "(x-vector 模式)"}`
      );
      onChanged();
    } catch (e: any) {
      if (!unmountedRef.current) {
        showErr(`音色上传失败: ${e?.message || String(e)}`);
      }
    }
  };

  const toggleRecording = async () => {
    if (recording && mediaRecRef.current) {
      try {
        mediaRecRef.current.stop();
      } catch {
        // ignore
      }
      setRecording(false);
      return;
    }
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (unmountedRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      streamRef.current = stream;
      const rec = new MediaRecorder(stream);
      recChunksRef.current = [];
      rec.ondataavailable = (ev) => {
        if (ev.data.size > 0) recChunksRef.current.push(ev.data);
      };
      rec.onerror = () => {
        stream?.getTracks().forEach((t) => t.stop());
        if (streamRef.current === stream) streamRef.current = null;
        mediaRecRef.current = null;
        if (!unmountedRef.current) {
          setRecording(false);
          showErr("录音过程中发生异常，请重试或改为上传参考音频");
        }
      };
      rec.onstop = () => {
        stream?.getTracks().forEach((t) => t.stop());
        if (streamRef.current === stream) streamRef.current = null;
        mediaRecRef.current = null;
        if (unmountedRef.current) return;
        const mime = rec.mimeType || "audio/webm";
        const blob = new Blob(recChunksRef.current, { type: mime });
        uploadVoiceBlob(blob, `recorded_voice.${extFromMime(mime)}`);
      };
      mediaRecRef.current = rec;
      rec.start();
      setRecording(true);
      showOk("正在录音（请自然朗读 5–10 秒，说完点击停止）...");
    } catch (e: any) {
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
        if (streamRef.current === stream) streamRef.current = null;
      }
      mediaRecRef.current = null;
      setRecording(false);
      showErr(
        `无法开启麦克风录音 (${e?.name || "Error"}: ${e?.message || "未检测到设备"})。` +
          `请确认在带麦克风的本机浏览器访问，或直接点击右侧「上传参考音频」导入音频文件。`
      );
    }
  };

  const playPreview = async () => {
    if (!draft) return;
    setPreviewLoading(true);
    setBanner(null);
    if (previewAudioRef.current) {
      previewAudioRef.current.pause();
      previewAudioRef.current = null;
    }
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    try {
      const params = new URLSearchParams({
        text: `你好，我是${draft.name}，这是我的专属全双工语音预览。`,
        voice_id: draft.voice_id,
        language: draft.voice_language || "auto",
      });
      const blob = await apiFetch<Blob>(
        `/api/personas/${draft.id}/voice-preview?${params.toString()}`
      );
      if (unmountedRef.current) return;
      const url = URL.createObjectURL(blob);
      previewUrlRef.current = url;
      const audio = new Audio(url);
      previewAudioRef.current = audio;
      const cleanupUrl = () => {
        if (previewUrlRef.current === url) {
          previewUrlRef.current = null;
        }
        URL.revokeObjectURL(url);
      };
      audio.onended = cleanupUrl;
      audio.onerror = () => {
        cleanupUrl();
        if (!unmountedRef.current) {
          showErr("试听音频播放失败，请检查浏览器音频输出");
        }
      };
      await audio.play();
    } catch (e: any) {
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
        previewUrlRef.current = null;
      }
      if (!unmountedRef.current) {
        showErr(`试听失败: ${e?.message || String(e)}`);
      }
    } finally {
      if (!unmountedRef.current) {
        setPreviewLoading(false);
      }
    }
  };

  const toggleKB = (kbId: string) => {
    if (!draft) return;
    const set = new Set(draft.bound_kb_ids);
    if (set.has(kbId)) set.delete(kbId);
    else set.add(kbId);
    setDraft({ ...draft, bound_kb_ids: Array.from(set) });
  };

  const toggleTool = (toolName: string) => {
    if (!draft) return;
    const allMode = draft.allowed_tools.includes("*");
    let next = allMode ? tools.map((t) => t.name) : [...draft.allowed_tools];
    if (next.includes(toolName)) next = next.filter((n) => n !== toolName);
    else next.push(toolName);
    setDraft({ ...draft, allowed_tools: next });
  };

  return (
    <div className="flex h-full overflow-hidden">
      {/* Persona list */}
      <div className="w-64 border-r border-slate-800 p-4 flex flex-col gap-3 bg-slate-950/60">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-200">我的性格角色</h2>
          <button
            onClick={createNew}
            className="p-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white"
            title="新建性格"
          >
            <Plus className="w-4 h-4" />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto space-y-1.5">
          {personas.map((p) => (
            <button
              key={p.id}
              onClick={() => setSelectedId(p.id)}
              className={`w-full text-left px-3 py-2.5 rounded-xl border transition flex items-center gap-2.5 ${
                p.id === selectedId
                  ? "bg-indigo-600/15 border-indigo-500/40 text-white"
                  : "border-transparent hover:bg-slate-900 text-slate-300"
              }`}
            >
              <span className="text-lg">{p.avatar}</span>
              <div className="min-w-0 flex-1">
                <div className="text-xs font-medium truncate">{p.name}</div>
                <div className="text-[11px] text-slate-500 truncate">{p.description}</div>
              </div>
            </button>
          ))}
        </div>
      </div>

      {/* Editor */}
      {draft && (
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          <div className="flex items-center justify-between border-b border-slate-800 pb-4">
            <div>
              <h1 className="text-lg font-semibold text-white">性格工坊 · {draft.name}</h1>
              <p className="text-xs text-slate-400">
                人设提示词 + Qwen3-TTS 音色克隆 + TurnGate 交互节奏 + 能力白名单
              </p>
            </div>
            <div className="flex items-center gap-2">
              {personas.length > 1 && (
                <button
                  onClick={remove}
                  className="px-3 py-2 rounded-xl border border-rose-500/30 text-rose-300 hover:bg-rose-500/10 text-xs flex items-center gap-1.5"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  删除
                </button>
              )}
              <button
                onClick={save}
                disabled={saving}
                className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center gap-1.5"
              >
                <Save className="w-3.5 h-3.5" />
                {saving ? "保存中..." : "保存性格"}
              </button>
            </div>
          </div>

          {banner && (
            <div
              className={`rounded-xl px-4 py-2.5 text-xs border flex items-center justify-between gap-2 ${
                banner.type === "error"
                  ? "bg-rose-500/10 border-rose-500/30 text-rose-200"
                  : "bg-emerald-500/10 border-emerald-500/30 text-emerald-200"
              }`}
            >
              <span>{banner.text}</span>
              <button
                type="button"
                onClick={() => setBanner(null)}
                className="opacity-70 hover:opacity-100 shrink-0"
              >
                关闭
              </button>
            </div>
          )}

          {/* Basic identity */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <label className="block text-xs text-slate-400 mb-1">角色名称</label>
              <input
                value={draft.name}
                onChange={(e) => setDraft({ ...draft, name: e.target.value })}
                className="w-full rounded-xl bg-slate-900 border border-slate-800 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">头像 Emoji & 主题色</label>
              <div className="flex gap-2">
                <input
                  value={draft.avatar}
                  onChange={(e) => setDraft({ ...draft, avatar: e.target.value })}
                  className="w-16 text-center rounded-xl bg-slate-900 border border-slate-800 px-2 py-2 text-sm"
                />
                <input
                  type="color"
                  value={draft.color || "#6366f1"}
                  onChange={(e) => setDraft({ ...draft, color: e.target.value })}
                  className="h-10 w-14 rounded-xl bg-slate-900 border border-slate-800 p-1"
                />
                <label className="flex items-center gap-2 text-xs text-slate-300 ml-2">
                  <input
                    type="checkbox"
                    checked={draft.is_default}
                    onChange={(e) => setDraft({ ...draft, is_default: e.target.checked })}
                  />
                  默认角色
                </label>
              </div>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">一句话简介</label>
              <input
                value={draft.description}
                onChange={(e) => setDraft({ ...draft, description: e.target.value })}
                className="w-full rounded-xl bg-slate-900 border border-slate-800 px-3 py-2 text-sm text-white"
              />
            </div>
          </div>

          {/* System Prompt */}
          <div>
            <label className="block text-xs text-slate-400 mb-1.5">System Prompt（核心人格、口吻与禁区）</label>
            <textarea
              rows={4}
              value={draft.system_prompt}
              onChange={(e) => setDraft({ ...draft, system_prompt: e.target.value })}
              className="w-full rounded-xl bg-slate-900 border border-slate-800 p-3 text-sm text-slate-100 leading-relaxed"
            />
          </div>

          {/* Personality sliders */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
            <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">性格特征滑块</h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {[
                ["conciseness", "回复简洁度"],
                ["colloquial", "口语化程度"],
                ["humor", "幽默风趣度"],
                ["proactivity", "主动追问倾向"],
              ].map(([key, label]) => {
                const val = Number((draft.traits as any)?.[key] ?? 0.6);
                return (
                  <div key={key} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-300">{label}</span>
                      <span className="font-mono text-indigo-300">{Math.round(val * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={val}
                      onChange={(e) =>
                        setDraft({
                          ...draft,
                          traits: { ...draft.traits, [key]: parseFloat(e.target.value) },
                        })
                      }
                      className="w-full accent-indigo-500"
                    />
                  </div>
                );
              })}
            </div>
          </div>

          {/* Voice Cloning */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4 space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
                  专属音色 · Qwen3-TTS-12Hz-0.6B-Base 克隆
                </h3>
                <p className="text-[11px] text-slate-400 mt-0.5">
                  可选内置预设音色，或直接网页录音 / 上传 3–15 秒人声克隆（留空参考文本会自动调用 0.6B ASR 转写）
                </p>
              </div>
              <button
                type="button"
                onClick={playPreview}
                disabled={previewLoading}
                className="px-3 py-1.5 rounded-lg bg-cyan-600/20 border border-cyan-500/30 text-cyan-300 hover:bg-cyan-600/30 text-xs flex items-center gap-1.5"
              >
                <Volume2 className="w-3.5 h-3.5" />
                {previewLoading ? "合成中..." : "试听当前音色"}
              </button>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">预设音色选择</label>
                <select
                  value={draft.voice_id.startsWith("preset_") ? draft.voice_id : "custom"}
                  onChange={(e) => {
                    if (e.target.value !== "custom") {
                      setDraft({ ...draft, voice_id: e.target.value, has_custom_voice: false });
                    }
                  }}
                  className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
                >
                  {Object.entries(PRESET_VOICE_LABELS).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                  {draft.has_custom_voice && (
                    <option value="custom">已上传/录制的自定义克隆音色 ({draft.voice_id})</option>
                  )}
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">语音语言偏好</label>
                <select
                  value={draft.voice_language}
                  onChange={(e) => setDraft({ ...draft, voice_language: e.target.value })}
                  className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
                >
                  <option value="auto">自动识别 (中英混合)</option>
                  <option value="Chinese">中文优先</option>
                  <option value="English">English 优先</option>
                </select>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={toggleRecording}
                className={`px-3.5 py-2 rounded-xl text-xs font-medium flex items-center gap-2 transition ${
                  recording
                    ? "bg-rose-600 text-white animate-pulse"
                    : "bg-slate-800 hover:bg-slate-700 text-slate-100"
                }`}
              >
                {recording ? <Square className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5 text-rose-400" />}
                {recording ? "停止录音并克隆" : "网页录制 3–15s 克隆音色"}
              </button>

              <label className="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-100 text-xs font-medium flex items-center gap-2 cursor-pointer">
                <Upload className="w-3.5 h-3.5 text-indigo-400" />
                上传参考音频 (WAV/MP3/M4A)
                <input
                  type="file"
                  accept="audio/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    e.target.value = "";
                    if (f) uploadVoiceBlob(f, f.name);
                  }}
                />
              </label>
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-1">参考音频文本（可留空由 ASR 自动识别）</label>
              <input
                value={draft.voice_ref_text}
                onChange={(e) => setDraft({ ...draft, voice_ref_text: e.target.value })}
                placeholder="参考音频里说的话（精准匹配能提升克隆还原度）"
                className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
              />
            </div>
          </div>

          {/* TurnGate Full-Duplex Rhythm */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4 space-y-4">
            <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
              TurnGate 全双工交互节奏
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">打断灵敏度（越高越容易一插话就停播）</span>
                  <span className="font-mono text-amber-300">
                    {Math.round((draft.jev_config?.barge_in_sensitivity ?? 0.55) * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.95}
                  step={0.05}
                  value={draft.jev_config?.barge_in_sensitivity ?? 0.55}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      jev_config: { ...draft.jev_config, barge_in_sensitivity: parseFloat(e.target.value) },
                    })
                  }
                  className="w-full accent-amber-500"
                />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">停顿等待耐心（越高越能容忍你边想边说）</span>
                  <span className="font-mono text-emerald-300">
                    {Math.round((draft.jev_config?.pause_patience ?? 0.45) * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.95}
                  step={0.05}
                  value={draft.jev_config?.pause_patience ?? 0.45}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      jev_config: { ...draft.jev_config, pause_patience: parseFloat(e.target.value) },
                    })
                  }
                  className="w-full accent-emerald-500"
                />
              </div>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">
                专属工具过渡口头禅（每行一句，调用慢工具前由 TurnGate 触发立即播报）
              </label>
              <textarea
                rows={3}
                value={fillersInput}
                onChange={(e) => setFillersInput(e.target.value)}
                placeholder={"例如：\n嗯，稍等我查一下。\n好的，我立刻帮你看看。"}
                className="w-full rounded-xl bg-slate-950 border border-slate-800 p-2.5 text-xs text-slate-200"
              />
            </div>
          </div>

          {/* Memory Scope, KB Binding & Tool Whitelist */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
              <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">绑定默认知识库 & 记忆</h3>
              <label className="flex items-center gap-2 text-xs text-slate-200">
                <input
                  type="checkbox"
                  checked={draft.share_user_profile_memory}
                  onChange={(e) => setDraft({ ...draft, share_user_profile_memory: e.target.checked })}
                />
                共享我的全局用户画像记忆（关闭则仅读取该角色专属记忆）
              </label>
              <div className="space-y-1.5 pt-2 border-t border-slate-800">
                <div className="text-[11px] text-slate-400">挂载知识库（不选默认检索全部个人知识库）</div>
                {kbs.length === 0 ? (
                  <div className="text-xs text-slate-500">暂无知识库，可先去「知识库」页面创建。</div>
                ) : (
                  kbs.map((kb) => (
                    <label key={kb.id} className="flex items-center gap-2 text-xs text-slate-300">
                      <input
                        type="checkbox"
                        checked={draft.bound_kb_ids.includes(kb.id)}
                        onChange={() => toggleKB(kb.id)}
                      />
                      <span>{kb.name}</span>
                      <span className="text-slate-500">({kb.doc_count} 文档)</span>
                    </label>
                  ))
                )}
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">允许调用的工具白名单</h3>
                <label className="flex items-center gap-1.5 text-[11px] text-indigo-300">
                  <input
                    type="checkbox"
                    checked={draft.allowed_tools.includes("*")}
                    onChange={(e) =>
                      setDraft({
                        ...draft,
                        allowed_tools: e.target.checked ? ["*"] : tools.map((t) => t.name),
                      })
                    }
                  />
                  允许全部已启用工具
                </label>
              </div>
              <div className="max-h-40 overflow-y-auto space-y-1.5">
                {tools.map((t) => {
                  const checked = draft.allowed_tools.includes("*") || draft.allowed_tools.includes(t.name);
                  return (
                    <label key={t.name} className="flex items-center gap-2 text-xs text-slate-300">
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={draft.allowed_tools.includes("*")}
                        onChange={() => toggleTool(t.name)}
                      />
                      <span className="font-mono text-[11px] text-cyan-300">{t.name}</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">
                        {t.source}
                      </span>
                    </label>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
