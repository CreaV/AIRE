import React, { useEffect, useState } from "react";
import { GitBranch, Globe, Plug, Plus, RefreshCw, ShieldAlert, Trash2, Wrench } from "lucide-react";
import { apiFetch, ToolItem, UserInfo } from "../api/client";

interface Props {
  user: UserInfo;
  tools: ToolItem[];
  onToolsChanged: () => void;
}

export const ToolsStudio: React.FC<Props> = ({ user, tools, onToolsChanged }) => {
  const [tab, setTab] = useState<"catalog" | "mcp" | "http" | "pipelines">("catalog");
  const [mcpServers, setMcpServers] = useState<any[]>([]);
  const [httpTools, setHttpTools] = useState<any[]>([]);
  const [pipelines, setPipelines] = useState<any[]>([]);
  const [banner, setBanner] = useState<{ type: "ok" | "error"; text: string } | null>(null);

  const showOk = (text: string) => setBanner({ type: "ok", text });
  const showErr = (text: string) => setBanner({ type: "error", text });

  // MCP form
  const [mcpName, setMcpName] = useState("");
  const [mcpTransport, setMcpTransport] = useState("sse");
  const [mcpUrl, setMcpUrl] = useState("");
  const [mcpCmd, setMcpCmd] = useState("");
  const [mcpArgs, setMcpArgs] = useState("");
  const [mcpGlobal, setMcpGlobal] = useState(false);
  const [mcpConfirm, setMcpConfirm] = useState(false);

  // HTTP tool form
  const [httpName, setHttpName] = useState("");
  const [httpDesc, setHttpDesc] = useState("");
  const [httpMethod, setHttpMethod] = useState("POST");
  const [httpUrl, setHttpUrl] = useState("");
  const [httpSchema, setHttpSchema] = useState(
    '{"type":"object","properties":{"query":{"type":"string","description":"输入参数"}},"required":["query"]}'
  );
  const [httpConfirm, setHttpConfirm] = useState(false);

  // Pipeline form
  const [plName, setPlName] = useState("");
  const [plDesc, setPlDesc] = useState("");
  const [plTrigger, setPlTrigger] = useState("");
  const [plStepsJson, setPlStepsJson] = useState(
    JSON.stringify(
      [
        { id: "s1", tool_name: "web_search", args_template: { query: "{{input}}", max_results: 3 }, depends_on: [] },
        { id: "s2", tool_name: "search_knowledge_base", args_template: { query: "{{input}}", top_k: 3 }, depends_on: [] },
      ],
      null,
      2
    )
  );

  const loadAll = async () => {
    try {
      const [m, h, p] = await Promise.all([
        apiFetch<{ servers: any[] }>("/api/tools/mcp"),
        apiFetch<{ http_tools: any[] }>("/api/tools/http"),
        apiFetch<{ pipelines: any[] }>("/api/tools/pipelines"),
      ]);
      setMcpServers(m.servers);
      setHttpTools(h.http_tools);
      setPipelines(p.pipelines);
    } catch (err: any) {
      showErr(`加载工具配置失败：${err?.message || String(err)}`);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const updatePolicy = async (t: ToolItem, patch: Partial<{ enabled: boolean; require_confirm: boolean }>) => {
    setBanner(null);
    try {
      await apiFetch(`/api/tools/policy/${encodeURIComponent(t.name)}`, {
        method: "PUT",
        body: JSON.stringify({
          enabled: patch.enabled ?? t.enabled,
          require_confirm: patch.require_confirm ?? t.require_confirm,
        }),
      });
      onToolsChanged();
    } catch (err: any) {
      showErr(`更新工具策略失败：${err?.message || String(err)}`);
    }
  };

  const reloadPlugins = async () => {
    setBanner(null);
    try {
      const res = await apiFetch<{ loaded: any[] }>("/api/tools/plugins/reload", { method: "POST" });
      showOk(
        `已热重载 Python 插件 (${res.loaded.length} 个): ${res.loaded
          .map((x) => `${x.name}[${x.status}]`)
          .join(", ")}`
      );
      onToolsChanged();
    } catch (err: any) {
      showErr(`热重载插件失败：${err?.message || String(err)}`);
    }
  };

  const addMcp = async (e: React.FormEvent) => {
    e.preventDefault();
    setBanner(null);
    try {
      const res = await apiFetch<{ server: any }>("/api/tools/mcp", {
        method: "POST",
        body: JSON.stringify({
          name: mcpName,
          transport: mcpTransport,
          url: mcpUrl,
          command: mcpCmd,
          args: mcpArgs.split(" ").map((s) => s.trim()).filter(Boolean),
          is_global: user.role === "admin" && mcpGlobal,
          require_confirm: mcpConfirm,
        }),
      });
      showOk(`MCP Server 已添加，状态：${res.server.last_status}`);
      setMcpName("");
      setMcpUrl("");
      setMcpCmd("");
      setMcpArgs("");
      await loadAll();
      onToolsChanged();
    } catch (err: any) {
      showErr(`添加失败: ${err?.message || String(err)}`);
    }
  };

  const syncMcp = async (serverId: string) => {
    setBanner(null);
    try {
      await apiFetch(`/api/tools/mcp/${serverId}/sync`, { method: "POST" });
      showOk("MCP 工具目录已重新同步");
      await loadAll();
      onToolsChanged();
    } catch (err: any) {
      showErr(`重同步 MCP 失败：${err?.message || String(err)}`);
    }
  };

  const deleteMcp = async (serverId: string) => {
    setBanner(null);
    try {
      await apiFetch(`/api/tools/mcp/${serverId}`, { method: "DELETE" });
      showOk("MCP Server 已删除");
      await loadAll();
      onToolsChanged();
    } catch (err: any) {
      showErr(`删除 MCP 失败：${err?.message || String(err)}`);
    }
  };

  const addHttpTool = async (e: React.FormEvent) => {
    e.preventDefault();
    setBanner(null);
    try {
      const parsedSchema = JSON.parse(httpSchema);
      await apiFetch("/api/tools/http", {
        method: "POST",
        body: JSON.stringify({
          name: httpName,
          description: httpDesc,
          method: httpMethod,
          url: httpUrl,
          parameters_schema: parsedSchema,
          require_confirm: httpConfirm,
        }),
      });
      showOk(`HTTP 工具 ${httpName} 已注册`);
      setHttpName("");
      setHttpDesc("");
      setHttpUrl("");
      await loadAll();
      onToolsChanged();
    } catch (err: any) {
      showErr(`注册失败: ${err?.message || String(err)}`);
    }
  };

  const deleteHttpTool = async (toolId: string) => {
    setBanner(null);
    try {
      await apiFetch(`/api/tools/http/${toolId}`, { method: "DELETE" });
      showOk("HTTP 工具已删除");
      await loadAll();
      onToolsChanged();
    } catch (err: any) {
      showErr(`删除 HTTP 工具失败：${err?.message || String(err)}`);
    }
  };

  const addPipeline = async (e: React.FormEvent) => {
    e.preventDefault();
    setBanner(null);
    try {
      const steps = JSON.parse(plStepsJson);
      await apiFetch("/api/tools/pipelines", {
        method: "POST",
        body: JSON.stringify({
          name: plName,
          description: plDesc,
          trigger_hint: plTrigger,
          steps,
        }),
      });
      showOk(`可复用流水线 ${plName} 已保存，现在可直接通过语音调用！`);
      setPlName("");
      setPlDesc("");
      setPlTrigger("");
      await loadAll();
      onToolsChanged();
    } catch (err: any) {
      showErr(`保存失败: ${err?.message || String(err)}`);
    }
  };

  const deletePipeline = async (pipelineId: string) => {
    setBanner(null);
    try {
      await apiFetch(`/api/tools/pipelines/${pipelineId}`, { method: "DELETE" });
      showOk("流水线已删除");
      await loadAll();
      onToolsChanged();
    } catch (err: any) {
      showErr(`删除流水线失败：${err?.message || String(err)}`);
    }
  };

  return (
    <div className="h-full overflow-y-auto p-6 space-y-6 max-w-6xl mx-auto">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-lg font-semibold text-white flex items-center gap-2">
            <Wrench className="w-5 h-5 text-cyan-400" />
            工具白名单 · MCP / 插件扩展 · 编排流水线
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            无宿主机 Shell 风险：Agent 只能组装并执行这里注册的白名单工具；高危外部工具支持语音/弹窗确认。
          </p>
        </div>

        <div className="flex gap-1.5 bg-slate-900 p-1 rounded-xl border border-slate-800">
          {[
            ["catalog", "工具白名单"],
            ["mcp", "MCP 扩展"],
            ["http", "外部 HTTP API"],
            ["pipelines", "可复用流水线"],
          ].map(([k, label]) => (
            <button
              key={k}
              type="button"
              onClick={() => setTab(k as any)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                tab === k ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              {label}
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

      {tab === "catalog" && (
        <div className="space-y-4">
          {user.role === "admin" && (
            <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3 text-xs">
              <span className="text-slate-300">
                管理员快速扩展：将 <code className="text-cyan-300">@tool</code> Python 文件放入{" "}
                <code className="text-indigo-300">backend/plugins/</code>{" "}
                点击右侧即可热重载。
              </span>
              <button
                type="button"
                onClick={reloadPlugins}
                className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white flex items-center gap-1.5"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                热重载 Python 插件
              </button>
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {tools.map((t) => (
              <div
                key={t.name}
                className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 flex flex-col justify-between gap-3"
              >
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold text-cyan-300">{t.name}</span>
                    <span className="text-[10px] px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 uppercase">
                      {t.source}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed">{t.description}</p>
                </div>
                <div className="flex items-center justify-between pt-2 border-t border-slate-800/80 text-xs">
                  <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={t.enabled}
                      onChange={(e) => updatePolicy(t, { enabled: e.target.checked })}
                    />
                    启用
                  </label>
                  <label className="flex items-center gap-1.5 text-amber-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={t.require_confirm}
                      onChange={(e) => updatePolicy(t, { require_confirm: e.target.checked })}
                    />
                    <ShieldAlert className="w-3.5 h-3.5" />
                    执行前需确认
                  </label>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === "mcp" && (
        <div className="space-y-5">
          <form onSubmit={addMcp} className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
            <h3 className="text-xs font-semibold text-slate-200 flex items-center gap-1.5">
              <Plug className="w-4 h-4 text-indigo-400" />
              接入标准 MCP Server
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <input
                value={mcpName}
                onChange={(e) => setMcpName(e.target.value)}
                required
                placeholder="服务名（例如 notion / smart_home）"
                className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
              />
              <select
                value={mcpTransport}
                onChange={(e) => setMcpTransport(e.target.value)}
                className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
              >
                <option value="sse">远程 SSE (所有用户可用)</option>
                <option value="streamable_http">远程 Streamable HTTP (所有用户可用)</option>
                {user.role === "admin" && <option value="stdio">本地 stdio (仅管理员)</option>}
              </select>
              {mcpTransport === "stdio" ? (
                <input
                  value={mcpCmd}
                  onChange={(e) => setMcpCmd(e.target.value)}
                  required
                  placeholder="命令，如 npx 或 uvx"
                  className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
                />
              ) : (
                <input
                  value={mcpUrl}
                  onChange={(e) => setMcpUrl(e.target.value)}
                  required
                  placeholder="https://your-mcp-server/sse"
                  className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
                />
              )}
            </div>
            {mcpTransport === "stdio" && (
              <input
                value={mcpArgs}
                onChange={(e) => setMcpArgs(e.target.value)}
                placeholder="命令参数（空格分隔）"
                className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
              />
            )}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-4 text-xs text-slate-300">
                <label className="flex items-center gap-1.5">
                  <input type="checkbox" checked={mcpConfirm} onChange={(e) => setMcpConfirm(e.target.checked)} />
                  该服务工具执行前需语音/弹窗确认
                </label>
                {user.role === "admin" && (
                  <label className="flex items-center gap-1.5">
                    <input type="checkbox" checked={mcpGlobal} onChange={(e) => setMcpGlobal(e.target.checked)} />
                    作为全局工具池对全部用户开放
                  </label>
                )}
              </div>
              <button
                type="submit"
                className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs flex items-center gap-1.5"
              >
                <Plus className="w-3.5 h-3.5" />
                连接并同步工具
              </button>
            </div>
          </form>

          <div className="space-y-2">
            {mcpServers.map((s) => (
              <div
                key={s.id}
                className="rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3 flex items-center justify-between"
              >
                <div className="text-xs space-y-0.5">
                  <div className="font-medium text-white flex items-center gap-2">
                    <span>{s.name}</span>
                    <span className="px-1.5 py-0.5 rounded bg-slate-800 text-[10px] text-cyan-300">{s.transport}</span>
                    {s.is_global && (
                      <span className="px-1.5 py-0.5 rounded bg-indigo-500/20 text-[10px] text-indigo-300">全局</span>
                    )}
                  </div>
                  <div className="text-slate-400">
                    {s.url || s.command} · 状态: <span className="text-emerald-300">{s.last_status}</span>
                    {s.last_error && <span className="text-rose-400 ml-2">{s.last_error}</span>}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => syncMcp(s.id)}
                    className="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200"
                  >
                    重同步
                  </button>
                  {s.can_delete && (
                    <button
                      type="button"
                      onClick={() => deleteMcp(s.id)}
                      className="p-1.5 text-slate-500 hover:text-rose-400"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === "http" && (
        <div className="space-y-5">
          <form onSubmit={addHttpTool} className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
            <h3 className="text-xs font-semibold text-slate-200 flex items-center gap-1.5">
              <Globe className="w-4 h-4 text-cyan-400" />
              零代码注册外部 HTTP API 工具（支持 Webhook / 智能家居 / 外部业务系统）
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
              <input
                value={httpName}
                onChange={(e) => setHttpName(e.target.value)}
                required
                placeholder="工具英文名，如 send_webhook"
                className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white font-mono"
              />
              <select
                value={httpMethod}
                onChange={(e) => setHttpMethod(e.target.value)}
                className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
              >
                <option value="POST">POST</option>
                <option value="GET">GET</option>
                <option value="PUT">PUT</option>
              </select>
              <input
                value={httpUrl}
                onChange={(e) => setHttpUrl(e.target.value)}
                required
                placeholder="https://api.example.com/action"
                className="md:col-span-2 rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
              />
            </div>
            <input
              value={httpDesc}
              onChange={(e) => setHttpDesc(e.target.value)}
              required
              placeholder="工具功能说明（写清楚何时调用，供大模型编排理解）"
              className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
            />
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">参数 JSON Schema</label>
              <textarea
                rows={3}
                value={httpSchema}
                onChange={(e) => setHttpSchema(e.target.value)}
                className="w-full rounded-xl bg-slate-950 border border-slate-800 p-2.5 text-xs font-mono text-cyan-200"
              />
            </div>
            <div className="flex items-center justify-between">
              <label className="flex items-center gap-1.5 text-xs text-amber-300">
                <input type="checkbox" checked={httpConfirm} onChange={(e) => setHttpConfirm(e.target.checked)} />
                高危操作：执行前需语音/弹窗审批
              </label>
              <button
                type="submit"
                className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs"
              >
                注册 HTTP 工具
              </button>
            </div>
          </form>

          <div className="space-y-2">
            {httpTools.map((h) => (
              <div
                key={h.id}
                className="rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3 flex items-center justify-between text-xs"
              >
                <div>
                  <span className="font-mono text-cyan-300 font-semibold">{h.name}</span>
                  <span className="ml-2 px-1.5 py-0.5 rounded bg-slate-800 text-[10px]">{h.method}</span>
                  <span className="ml-2 text-slate-400">{h.url}</span>
                  <div className="text-slate-500 mt-0.5">{h.description}</div>
                </div>
                {h.can_delete && (
                  <button
                    type="button"
                    onClick={() => deleteHttpTool(h.id)}
                    className="p-1.5 text-slate-500 hover:text-rose-400"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === "pipelines" && (
        <div className="space-y-5">
          <form onSubmit={addPipeline} className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
            <h3 className="text-xs font-semibold text-slate-200 flex items-center gap-1.5">
              <GitBranch className="w-4 h-4 text-emerald-400" />
              创建可复用工具编排流水线（支持并行依赖层与 {"{{steps.s1}}"} 传参）
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <input
                value={plName}
                onChange={(e) => setPlName(e.target.value)}
                required
                placeholder="流水线名称，如 daily_research"
                className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
              />
              <input
                value={plDesc}
                onChange={(e) => setPlDesc(e.target.value)}
                required
                placeholder="功能描述"
                className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
              />
              <input
                value={plTrigger}
                onChange={(e) => setPlTrigger(e.target.value)}
                placeholder="语音触发提示，如：帮我做一次综合调研"
                className="rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
              />
            </div>
            <textarea
              rows={6}
              value={plStepsJson}
              onChange={(e) => setPlStepsJson(e.target.value)}
              className="w-full rounded-xl bg-slate-950 border border-slate-800 p-3 text-xs font-mono text-emerald-200"
            />
            <div className="flex justify-end">
              <button
                type="submit"
                className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs"
              >
                保存并暴露为语音工具
              </button>
            </div>
          </form>

          <div className="space-y-2">
            {pipelines.map((p) => (
              <div
                key={p.id}
                className="rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3 flex items-center justify-between text-xs"
              >
                <div>
                  <div className="font-semibold text-emerald-300">{p.name}</div>
                  <div className="text-slate-400">
                    {p.description} · {p.steps.length} 个编排节点
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => deletePipeline(p.id)}
                  className="p-1.5 text-slate-500 hover:text-rose-400"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
