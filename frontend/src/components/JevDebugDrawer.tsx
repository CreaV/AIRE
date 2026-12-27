import React from "react";
import { Activity, Cpu, Trash2, X } from "lucide-react";

export interface JevEvent {
  mode: string;
  resolved: Record<string, any>;
  raw?: Array<{ id: string; choice: string; probabilities: Record<string, number> }>;
  latency_ms: number;
  model?: string;
  timestamp: number;
}

export interface LatencySnapshot {
  asr_ms: number;
  jev_ms: number;
  llm_ttft_ms: number;
  tts_ttfa_ms: number;
  e2e_ms: number;
}

interface Props {
  open: boolean;
  onClose: () => void;
  events: JevEvent[];
  latency: LatencySnapshot | null;
  onClear: () => void;
}

export const JevDebugDrawer: React.FC<Props> = ({ open, onClose, events, latency, onClear }) => {
  if (!open) return null;

  return (
    <aside className="w-80 shrink-0 border-l border-slate-800/80 bg-slate-950/90 backdrop-blur-md flex flex-col h-full">
      <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
        <div className="flex items-center gap-2 text-sm font-medium text-slate-100">
          <Cpu className="w-4 h-4 text-cyan-400" />
          <span>Smart Turn + 语义决策监控</span>
        </div>
        <div className="flex items-center gap-1">
          <button
            onClick={onClear}
            title="清空记录"
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-200 hover:bg-slate-800"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-200 hover:bg-slate-800"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Latency metrics */}
      <div className="p-3 border-b border-slate-800/80">
        <div className="text-[11px] uppercase tracking-wider text-slate-400 mb-2 flex items-center gap-1.5">
          <Activity className="w-3.5 h-3.5 text-emerald-400" />
          最近一轮各段耗时 (ms)
        </div>
        <div className="grid grid-cols-2 gap-2 text-xs">
          <div className="rounded-lg bg-slate-900 border border-slate-800 p-2">
            <div className="text-slate-400 text-[11px]">0.6B ASR</div>
            <div className="font-mono text-sm text-cyan-300">{latency ? `${latency.asr_ms} ms` : "--"}</div>
          </div>
          <div className="rounded-lg bg-slate-900 border border-slate-800 p-2">
            <div className="text-slate-400 text-[11px]">TurnGate 决策</div>
            <div className="font-mono text-sm text-indigo-300">{latency ? `${latency.jev_ms} ms` : "--"}</div>
          </div>
          <div className="rounded-lg bg-slate-900 border border-slate-800 p-2">
            <div className="text-slate-400 text-[11px]">LLM TTFT</div>
            <div className="font-mono text-sm text-amber-300">{latency ? `${latency.llm_ttft_ms} ms` : "--"}</div>
          </div>
          <div className="rounded-lg bg-slate-900 border border-slate-800 p-2">
            <div className="text-slate-400 text-[11px]">0.6B TTS 首块</div>
            <div className="font-mono text-sm text-emerald-300">{latency ? `${latency.tts_ttfa_ms} ms` : "--"}</div>
          </div>
        </div>
      </div>

      {/* Live Jev decision feed */}
      <div className="flex-1 overflow-y-auto p-3 space-y-2.5">
        {events.length === 0 ? (
          <div className="text-xs text-slate-500 text-center py-8">
            开始全双工对话后，这里将实时显示 Smart Turn v3 音频完整度、回声防护与 Qwen3.5-2B 语义拒识/路由决策。
          </div>
        ) : (
          events.map((ev, idx) => (
            <div
              key={`${ev.timestamp}-${idx}`}
              className="rounded-xl border border-slate-800 bg-slate-900/80 p-3 space-y-2 text-xs"
            >
              <div className="flex items-center justify-between">
                <span
                  className={`px-2 py-0.5 rounded-full text-[10px] font-medium ${
                    ev.mode === "speaking"
                      ? "bg-amber-500/20 text-amber-300"
                      : "bg-indigo-500/20 text-indigo-300"
                  }`}
                >
                  {ev.mode === "speaking" ? "插话判定" : "话轮 + 路由"}
                </span>
                <span className="font-mono text-[11px] text-slate-400">{ev.latency_ms} ms</span>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {ev.resolved.action && (
                  <span
                    className={`px-2 py-0.5 rounded font-mono text-[11px] ${
                      ev.resolved.action === "YIELD"
                        ? "bg-rose-500/20 text-rose-300"
                        : "bg-emerald-500/20 text-emerald-300"
                    }`}
                  >
                    {ev.resolved.action}
                  </span>
                )}
                {ev.resolved.turn && (
                  <span
                    className={`px-2 py-0.5 rounded font-mono text-[11px] ${
                      ev.resolved.turn === "RESPOND"
                        ? "bg-emerald-500/20 text-emerald-300"
                        : ev.resolved.turn === "IGNORE"
                        ? "bg-slate-700/80 text-slate-300"
                        : "bg-amber-500/20 text-amber-300"
                    }`}
                  >
                    {ev.resolved.turn === "IGNORE" ? "IGNORE (拒识)" : ev.resolved.turn}
                  </span>
                )}
                {ev.resolved.route && ev.resolved.route !== "IGNORE" && (
                  <span className="px-2 py-0.5 rounded font-mono text-[11px] bg-cyan-500/20 text-cyan-300">
                    {ev.resolved.route}
                  </span>
                )}
                {ev.resolved.confirm && (
                  <span className="px-2 py-0.5 rounded font-mono text-[11px] bg-purple-500/20 text-purple-300">
                    {ev.resolved.confirm}
                  </span>
                )}
              </div>

              {ev.raw && ev.raw.length > 0 && (
                <div className="space-y-1.5 pt-1 border-t border-slate-800/80">
                  {ev.raw.map((q) => (
                    <div key={q.id} className="space-y-1">
                      <div className="text-[10px] text-slate-400 uppercase">{q.id}</div>
                      {Object.entries(q.probabilities).map(([opt, prob]) => (
                        <div key={opt} className="flex items-center gap-2">
                          <span className="w-20 truncate font-mono text-[10px] text-slate-300">{opt}</span>
                          <div className="flex-1 h-1.5 rounded-full bg-slate-800 overflow-hidden">
                            <div
                              className="h-full bg-gradient-to-r from-indigo-500 to-cyan-400 rounded-full"
                              style={{ width: `${Math.round(prob * 100)}%` }}
                            />
                          </div>
                          <span className="w-9 text-right font-mono text-[10px] text-slate-400">
                            {Math.round(prob * 100)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))
        )}
      </div>
    </aside>
  );
};
