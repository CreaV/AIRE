import React, { useEffect, useState } from "react";
import { Brain, Pin, Plus, Search, Trash2 } from "lucide-react";
import { apiFetch, MemoryEntry, PersonaItem } from "../api/client";

interface Props {
  personas: PersonaItem[];
}

export const MemoryView: React.FC<Props> = ({ personas }) => {
  const [memories, setMemories] = useState<MemoryEntry[]>([]);
  const [scope, setScope] = useState<"all" | "global" | "persona">("all");
  const [q, setQ] = useState("");
  const [newContent, setNewContent] = useState("");
  const [newScopePersonaId, setNewScopePersonaId] = useState<string>("");
  const [newCategory, setNewCategory] = useState("profile");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editText, setEditText] = useState("");
  const [banner, setBanner] = useState<{ type: "ok" | "error"; text: string } | null>(null);

  const showOk = (text: string) => setBanner({ type: "ok", text });
  const showErr = (text: string) => setBanner({ type: "error", text });

  const load = async () => {
    try {
      const params = new URLSearchParams();
      if (scope !== "all") params.set("scope", scope);
      if (q.trim()) params.set("q", q.trim());
      const res = await apiFetch<{ memories: MemoryEntry[] }>(`/api/memories?${params.toString()}`);
      setMemories(res.memories);
    } catch (err: any) {
      showErr(`加载记忆列表失败：${err?.message || String(err)}`);
    }
  };

  useEffect(() => {
    load();
  }, [scope]);

  const add = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newContent.trim()) return;
    setBanner(null);
    try {
      await apiFetch("/api/memories", {
        method: "POST",
        body: JSON.stringify({
          content: newContent.trim(),
          persona_id: newScopePersonaId || null,
          category: newCategory,
          pinned: false,
        }),
      });
      setNewContent("");
      showOk("长期记忆已添加");
      await load();
    } catch (err: any) {
      showErr(`添加记忆失败：${err?.message || String(err)}`);
    }
  };

  const togglePin = async (m: MemoryEntry) => {
    setBanner(null);
    try {
      await apiFetch(`/api/memories/${m.id}`, {
        method: "PATCH",
        body: JSON.stringify({ pinned: !m.pinned }),
      });
      await load();
    } catch (err: any) {
      showErr(`更新钉选状态失败：${err?.message || String(err)}`);
    }
  };

  const saveEdit = async (id: string) => {
    const trimmed = editText.trim();
    if (!trimmed) {
      showErr("记忆内容不能为空");
      return;
    }
    setBanner(null);
    try {
      await apiFetch(`/api/memories/${id}`, {
        method: "PATCH",
        body: JSON.stringify({ content: trimmed }),
      });
      setEditingId(null);
      showOk("记忆已更新");
      await load();
    } catch (err: any) {
      showErr(`更新记忆失败：${err?.message || String(err)}`);
    }
  };

  const remove = async (id: string) => {
    setBanner(null);
    try {
      await apiFetch(`/api/memories/${id}`, { method: "DELETE" });
      showOk("记忆已删除");
      await load();
    } catch (err: any) {
      showErr(`删除记忆失败：${err?.message || String(err)}`);
    }
  };

  const personaName = (pid: string | null) =>
    pid ? personas.find((p) => p.id === pid)?.name || "特定角色" : "全局共享画像";

  return (
    <div className="h-full overflow-y-auto p-6 space-y-6 max-w-5xl mx-auto">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-lg font-semibold text-white flex items-center gap-2">
            <Brain className="w-5 h-5 text-purple-400" />
            三层长期记忆库
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            对话后后台异步抽取并自动合并冲突事实 · 全局画像跨角色共享，相处经历按角色隔离
          </p>
        </div>

        <div className="flex items-center gap-2">
          {(["all", "global", "persona"] as const).map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => setScope(s)}
              className={`px-3 py-1.5 rounded-lg text-xs transition ${
                scope === s ? "bg-indigo-600 text-white" : "bg-slate-900 text-slate-400 hover:text-white"
              }`}
            >
              {s === "all" ? "全部记忆" : s === "global" ? "全局用户画像" : "角色专属记忆"}
            </button>
          ))}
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

      {/* Add memory manually */}
      <form onSubmit={add} className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
        <div className="text-xs font-medium text-slate-300">手动写入一条长期记忆</div>
        <div className="flex flex-wrap gap-2">
          <input
            value={newContent}
            onChange={(e) => setNewContent(e.target.value)}
            placeholder="例如：我常驻上海，主要做具身智能和语音系统研发，喜欢直奔主题的回复。"
            className="flex-1 min-w-64 rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
          />
          <select
            value={newScopePersonaId}
            onChange={(e) => setNewScopePersonaId(e.target.value)}
            className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-slate-200"
          >
            <option value="">全局共享画像</option>
            {personas.map((p) => (
              <option key={p.id} value={p.id}>
                仅限 {p.name}
              </option>
            ))}
          </select>
          <select
            value={newCategory}
            onChange={(e) => setNewCategory(e.target.value)}
            className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-slate-200"
          >
            <option value="profile">画像 (profile)</option>
            <option value="preference">偏好 (preference)</option>
            <option value="fact">事实 (fact)</option>
            <option value="relationship">约定 (relationship)</option>
            <option value="event">经历 (event)</option>
          </select>
          <button
            type="submit"
            className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs flex items-center gap-1"
          >
            <Plus className="w-3.5 h-3.5" />
            添加
          </button>
        </div>
      </form>

      {/* Search */}
      <div className="flex gap-2">
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && load()}
          placeholder="搜索记忆关键词..."
          className="flex-1 rounded-xl bg-slate-900 border border-slate-800 px-3.5 py-2 text-xs text-white"
        />
        <button
          type="button"
          onClick={load}
          className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 flex items-center gap-1.5"
        >
          <Search className="w-3.5 h-3.5" />
          过滤
        </button>
      </div>

      {/* List */}
      <div className="space-y-2.5">
        {memories.length === 0 ? (
          <div className="text-center text-xs text-slate-500 py-14 rounded-2xl border border-dashed border-slate-800">
            暂无长期记忆。开始对话后系统会自动在后台为你提炼并更新，也可以上方手动添加。
          </div>
        ) : (
          memories.map((m) => (
            <div
              key={m.id}
              className={`rounded-xl border p-3.5 flex items-start justify-between gap-4 transition ${
                m.pinned
                  ? "border-purple-500/40 bg-purple-500/5"
                  : "border-slate-800 bg-slate-900/60"
              }`}
            >
              <div className="flex-1 space-y-1.5">
                <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                  <span
                    className={`px-2 py-0.5 rounded-full ${
                      m.scope === "global"
                        ? "bg-indigo-500/20 text-indigo-300"
                        : "bg-pink-500/20 text-pink-300"
                    }`}
                  >
                    {personaName(m.persona_id)}
                  </span>
                  <span className="px-2 py-0.5 rounded-full bg-slate-800 text-slate-300">{m.category}</span>
                  <span className="px-2 py-0.5 rounded-full bg-slate-800 text-slate-400">{m.tier}</span>
                </div>
                {editingId === m.id ? (
                  <div className="flex gap-2">
                    <input
                      value={editText}
                      onChange={(e) => setEditText(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") saveEdit(m.id);
                        if (e.key === "Escape") setEditingId(null);
                      }}
                      className="flex-1 rounded-lg bg-slate-950 border border-indigo-500 px-2.5 py-1 text-xs text-white"
                    />
                    <button
                      type="button"
                      onClick={() => saveEdit(m.id)}
                      className="px-3 py-1 rounded-lg bg-indigo-600 text-white text-xs"
                    >
                      保存
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditingId(null)}
                      className="px-2 py-1 rounded-lg bg-slate-800 text-slate-300 text-xs"
                    >
                      取消
                    </button>
                  </div>
                ) : (
                  <p
                    onDoubleClick={() => {
                      setEditingId(m.id);
                      setEditText(m.content);
                    }}
                    title="双击可编辑"
                    className="text-xs text-slate-100 leading-relaxed cursor-text"
                  >
                    {m.content}
                  </p>
                )}
              </div>
              <div className="flex items-center gap-1 shrink-0">
                <button
                  type="button"
                  onClick={() => togglePin(m)}
                  className={`p-1.5 rounded-lg transition ${
                    m.pinned ? "text-purple-400 bg-purple-500/20" : "text-slate-500 hover:text-slate-200"
                  }`}
                  title={m.pinned ? "取消钉选" : "钉选（始终注入上下文）"}
                >
                  <Pin className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => remove(m.id)}
                  className="p-1.5 rounded-lg text-slate-500 hover:text-rose-400"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
};
