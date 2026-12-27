import React, { useEffect, useRef, useState } from "react";
import { BookOpen, FileText, Globe, Plus, RefreshCw, Search, Trash2, Upload } from "lucide-react";
import { apiFetch, KBItem } from "../api/client";

interface Props {
  kbs: KBItem[];
  onChanged: () => void;
}

export const KnowledgeBaseView: React.FC<Props> = ({ kbs, onChanged }) => {
  const [activeKbId, setActiveKbId] = useState<string>(kbs[0]?.id || "");
  const [newName, setNewName] = useState("");
  const [newDesc, setNewDesc] = useState("");
  const [docs, setDocs] = useState<any[]>([]);
  const [urlInput, setUrlInput] = useState("");
  const [chunks, setChunks] = useState<any[] | null>(null);
  const [searchQ, setSearchQ] = useState("");
  const [searchHits, setSearchHits] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const [banner, setBanner] = useState<{ type: "ok" | "error"; text: string } | null>(null);

  const docsReqRef = useRef(0);
  const showOk = (text: string) => setBanner({ type: "ok", text });
  const showErr = (text: string) => setBanner({ type: "error", text });

  const loadDocs = async (kbId: string, silent = false) => {
    const reqId = ++docsReqRef.current;
    if (!kbId) {
      setDocs([]);
      return;
    }
    try {
      const res = await apiFetch<{ documents: any[] }>(`/api/kbs/${kbId}/documents`);
      if (reqId !== docsReqRef.current) return;
      setDocs(res.documents);
    } catch (err: any) {
      if (reqId !== docsReqRef.current) return;
      if (!silent) {
        showErr(`加载文档列表失败：${err?.message || String(err)}`);
      }
    }
  };

  useEffect(() => {
    if (kbs.length === 0) {
      if (activeKbId) setActiveKbId("");
      return;
    }
    if (!activeKbId || !kbs.some((k) => k.id === activeKbId)) {
      setActiveKbId(kbs[0].id);
    }
  }, [kbs, activeKbId]);

  useEffect(() => {
    setChunks(null);
    setSearchHits([]);
    if (activeKbId) {
      loadDocs(activeKbId);
    } else {
      docsReqRef.current++;
      setDocs([]);
    }
  }, [activeKbId]);

  const hasProcessing = docs.some((d) => d.status === "processing");

  useEffect(() => {
    if (!activeKbId || !hasProcessing) return;
    let cancelled = false;
    const timer = window.setInterval(async () => {
      try {
        const res = await apiFetch<{ documents: any[] }>(`/api/kbs/${activeKbId}/documents`);
        if (cancelled) return;
        setDocs(res.documents);
        onChanged();
      } catch {
        // retry on next tick
      }
    }, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeKbId, hasProcessing]);

  const createKb = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim()) return;
    setBanner(null);
    try {
      const res = await apiFetch<{ kb: KBItem }>("/api/kbs", {
        method: "POST",
        body: JSON.stringify({ name: newName.trim(), description: newDesc.trim() }),
      });
      setNewName("");
      setNewDesc("");
      setActiveKbId(res.kb.id);
      showOk(`已创建知识库「${res.kb.name}」`);
      onChanged();
    } catch (err: any) {
      showErr(`创建知识库失败：${err?.message || String(err)}`);
    }
  };

  const deleteKb = async (kbId: string) => {
    if (!confirm("确认删除该知识库及其全部切片索引吗？")) return;
    setBanner(null);
    try {
      await apiFetch(`/api/kbs/${kbId}`, { method: "DELETE" });
      if (activeKbId === kbId) {
        setActiveKbId("");
        setDocs([]);
        setChunks(null);
        setSearchHits([]);
      }
      showOk("知识库已删除");
      onChanged();
    } catch (err: any) {
      showErr(`删除知识库失败：${err?.message || String(err)}`);
    }
  };

  const uploadFiles = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0 || !activeKbId) return;
    const fileList = Array.from(files);
    e.target.value = "";
    const targetKbId = activeKbId;
    setBusy(true);
    setBanner(null);
    try {
      for (const f of fileList) {
        const fd = new FormData();
        fd.append("file", f);
        await apiFetch(`/api/kbs/${targetKbId}/upload`, { method: "POST", body: fd });
      }
      await loadDocs(targetKbId);
      onChanged();
      showOk(`已提交 ${fileList.length} 个文档，正在后台解析与向量化`);
    } catch (err: any) {
      showErr(`上传文档失败：${err?.message || String(err)}`);
    } finally {
      setBusy(false);
    }
  };

  const importUrl = async () => {
    if (!urlInput.trim() || !activeKbId) return;
    const targetKbId = activeKbId;
    setBusy(true);
    setBanner(null);
    try {
      await apiFetch(`/api/kbs/${targetKbId}/import-url`, {
        method: "POST",
        body: JSON.stringify({ url: urlInput.trim() }),
      });
      setUrlInput("");
      await loadDocs(targetKbId);
      onChanged();
      showOk("已提交网页抓取任务，正在后台切片入库");
    } catch (err: any) {
      showErr(`抓取网页失败：${err?.message || String(err)}`);
    } finally {
      setBusy(false);
    }
  };

  const previewChunks = async (docId: string) => {
    if (!activeKbId) return;
    setBanner(null);
    try {
      const r = await apiFetch<{ chunks: any[] }>(`/api/kbs/${activeKbId}/documents/${docId}/chunks`);
      setChunks(r.chunks);
    } catch (err: any) {
      showErr(`加载切片失败：${err?.message || String(err)}`);
    }
  };

  const deleteDoc = async (docId: string) => {
    if (!activeKbId) return;
    setBanner(null);
    try {
      await apiFetch(`/api/kbs/${activeKbId}/documents/${docId}`, { method: "DELETE" });
      setChunks(null);
      await loadDocs(activeKbId);
      onChanged();
      showOk("文档已删除");
    } catch (err: any) {
      showErr(`删除文档失败：${err?.message || String(err)}`);
    }
  };

  const runSearch = async () => {
    if (!searchQ.trim()) return;
    setBanner(null);
    try {
      const res = await apiFetch<{ hits: any[] }>("/api/kbs/search", {
        method: "POST",
        body: JSON.stringify({
          query: searchQ.trim(),
          kb_ids: activeKbId ? [activeKbId] : [],
          top_k: 5,
        }),
      });
      setSearchHits(res.hits);
    } catch (err: any) {
      showErr(`检索失败：${err?.message || String(err)}`);
    }
  };

  return (
    <div className="flex h-full overflow-hidden">
      {/* Left KB list */}
      <div className="w-72 border-r border-slate-800 p-4 flex flex-col gap-4 bg-slate-950/60">
        <h2 className="text-sm font-semibold text-slate-200 flex items-center gap-2">
          <BookOpen className="w-4 h-4 text-indigo-400" />
          个人知识库分组
        </h2>
        <form onSubmit={createKb} className="space-y-2">
          <input
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            placeholder="新建知识库名称..."
            className="w-full rounded-xl bg-slate-900 border border-slate-800 px-3 py-2 text-xs text-white"
          />
          <div className="flex gap-2">
            <input
              value={newDesc}
              onChange={(e) => setNewDesc(e.target.value)}
              placeholder="简短描述（可选）"
              className="flex-1 rounded-xl bg-slate-900 border border-slate-800 px-3 py-1.5 text-xs text-white"
            />
            <button
              type="submit"
              className="px-3 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs flex items-center gap-1"
            >
              <Plus className="w-3.5 h-3.5" />
              新建
            </button>
          </div>
        </form>

        <div className="flex-1 overflow-y-auto space-y-1.5">
          {kbs.map((kb) => (
            <div
              key={kb.id}
              onClick={() => setActiveKbId(kb.id)}
              className={`p-3 rounded-xl border cursor-pointer flex items-center justify-between transition ${
                kb.id === activeKbId
                  ? "bg-indigo-600/15 border-indigo-500/40 text-white"
                  : "border-transparent hover:bg-slate-900 text-slate-300"
              }`}
            >
              <div className="min-w-0">
                <div className="text-xs font-medium truncate">{kb.name}</div>
                <div className="text-[11px] text-slate-500">
                  {kb.doc_count} 文档 · {kb.chunk_count} 切片
                </div>
              </div>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  deleteKb(kb.id);
                }}
                className="p-1 text-slate-500 hover:text-rose-400"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          ))}
        </div>
      </div>

      {/* Right documents & hybrid recall test */}
      <div className="flex-1 overflow-y-auto p-6 space-y-6">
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

        {!activeKbId ? (
          <div className="text-sm text-slate-500 py-20 text-center">请先在左侧创建或选择一个知识库。</div>
        ) : (
          <>
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
              <div>
                <h1 className="text-lg font-semibold text-white">
                  {kbs.find((k) => k.id === activeKbId)?.name}
                </h1>
                <p className="text-xs text-slate-400">
                  支持 PDF / Markdown / TXT / DOCX 上传与网页导入 · LanceDB + BM25 混合召回（零 GPU 显存占用）
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => loadDocs(activeKbId)}
                  className="p-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300"
                  title="刷新解析状态"
                >
                  <RefreshCw className={`w-4 h-4 ${hasProcessing ? "animate-spin text-amber-300" : ""}`} />
                </button>
                <label className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center gap-2 cursor-pointer">
                  <Upload className="w-3.5 h-3.5" />
                  {busy ? "处理中..." : "上传文档"}
                  <input
                    type="file"
                    multiple
                    accept=".pdf,.md,.txt,.docx,.csv,.json,.py,.ts,.js"
                    className="hidden"
                    onChange={uploadFiles}
                  />
                </label>
              </div>
            </div>

            {/* URL import */}
            <div className="flex gap-2">
              <input
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="输入网页 URL（例如技术文档链接）直接抓取入库..."
                className="flex-1 rounded-xl bg-slate-900 border border-slate-800 px-3.5 py-2 text-xs text-white"
              />
              <button
                type="button"
                onClick={importUrl}
                disabled={busy}
                className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs flex items-center gap-1.5"
              >
                <Globe className="w-3.5 h-3.5 text-cyan-400" />
                抓取网页
              </button>
            </div>

            {/* Documents table */}
            <div className="space-y-2">
              {docs.length === 0 ? (
                <div className="rounded-2xl border border-dashed border-slate-800 py-10 text-center text-xs text-slate-500">
                  暂无文档，点击右上角上传文件或粘贴网页链接即可后台切分建库。
                </div>
              ) : (
                docs.map((d) => (
                  <div
                    key={d.id}
                    className="rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3 flex items-center justify-between gap-4"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <FileText className="w-4 h-4 text-indigo-400 shrink-0" />
                      <div className="min-w-0">
                        <div className="text-xs font-medium text-slate-100 truncate">{d.filename}</div>
                        <div className="text-[11px] text-slate-500">
                          {d.chunk_count} 切片 · {d.char_count} 字符
                          {d.error_msg && <span className="text-rose-400 ml-2">{d.error_msg}</span>}
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] ${
                          d.status === "ready"
                            ? "bg-emerald-500/20 text-emerald-300"
                            : d.status === "error"
                            ? "bg-rose-500/20 text-rose-300"
                            : "bg-amber-500/20 text-amber-300"
                        }`}
                      >
                        {d.status}
                      </span>
                      <button
                        type="button"
                        onClick={() => previewChunks(d.id)}
                        className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px] text-slate-300"
                      >
                        预览切片
                      </button>
                      <button
                        type="button"
                        onClick={() => deleteDoc(d.id)}
                        className="p-1.5 text-slate-500 hover:text-rose-400"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                ))
              )}
            </div>

            {chunks && (
              <div className="rounded-2xl border border-indigo-500/30 bg-slate-900/90 p-4 space-y-2">
                <div className="flex justify-between items-center">
                  <span className="text-xs font-semibold text-indigo-300">切片预览（前 {chunks.length} 条）</span>
                  <button
                    type="button"
                    onClick={() => setChunks(null)}
                    className="text-xs text-slate-400 hover:text-white"
                  >
                    关闭
                  </button>
                </div>
                <div className="max-h-60 overflow-y-auto space-y-2">
                  {chunks.map((c) => (
                    <div key={c.id} className="p-2.5 rounded-lg bg-slate-950 text-xs text-slate-300 whitespace-pre-wrap">
                      <span className="text-indigo-400 font-mono mr-2">#{c.chunk_index}</span>
                      {c.content}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Hybrid Recall Test */}
            <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
              <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
                混合召回测试 (Vector + BM25 RRF)
              </h3>
              <div className="flex gap-2">
                <input
                  value={searchQ}
                  onChange={(e) => setSearchQ(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && runSearch()}
                  placeholder="输入测试问题验证召回质量..."
                  className="flex-1 rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white"
                />
                <button
                  type="button"
                  onClick={runSearch}
                  className="px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs flex items-center gap-1.5"
                >
                  <Search className="w-3.5 h-3.5" />
                  检索测试
                </button>
              </div>
              {searchHits.length > 0 && (
                <div className="space-y-2">
                  {searchHits.map((h, i) => (
                    <div
                      key={h.chunk_id || i}
                      className="rounded-xl bg-slate-950 border border-slate-800 p-3 text-xs space-y-1"
                    >
                      <div className="flex justify-between text-[11px] text-slate-400">
                        <span className="text-cyan-300">{h.filename}</span>
                        <span className="font-mono">RRF={h.score}</span>
                      </div>
                      <p className="text-slate-200 whitespace-pre-wrap">{h.content}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
};
