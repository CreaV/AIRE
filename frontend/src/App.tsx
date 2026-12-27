import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  BookOpen,
  Brain,
  LogOut,
  MessageSquarePlus,
  Mic,
  Settings,
  Sparkles,
  Trash2,
  Wrench,
} from "lucide-react";
import { apiFetch, ConversationItem, KBItem, PersonaItem, ToolItem, UserInfo } from "./api/client";
import { AuthView } from "./components/AuthView";
import { KnowledgeBaseView } from "./pages/KnowledgeBaseView";
import { MemoryView } from "./pages/MemoryView";
import { PersonaStudio } from "./pages/PersonaStudio";
import { SettingsView } from "./pages/SettingsView";
import { ToolsStudio } from "./pages/ToolsStudio";
import { ChatBubble, VoiceStage } from "./pages/VoiceStage";

type NavTab = "voice" | "personas" | "kb" | "memory" | "tools" | "settings";

export const App: React.FC = () => {
  const [user, setUser] = useState<UserInfo | null>(null);
  const [checkingAuth, setCheckingAuth] = useState(true);
  const [tab, setTab] = useState<NavTab>("voice");

  const [personas, setPersonas] = useState<PersonaItem[]>([]);
  const [activePersonaId, setActivePersonaId] = useState<string>("");
  const [conversations, setConversations] = useState<ConversationItem[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [convMessages, setConvMessages] = useState<ChatBubble[]>([]);
  const [kbs, setKbs] = useState<KBItem[]>([]);
  const [tools, setTools] = useState<ToolItem[]>([]);
  const openReqRef = useRef(0);

  const loadWorkspaceData = useCallback(async () => {
    const [pRes, cRes, kRes, tRes] = await Promise.all([
      apiFetch<{ personas: PersonaItem[] }>("/api/personas"),
      apiFetch<{ conversations: ConversationItem[] }>("/api/conversations"),
      apiFetch<{ kbs: KBItem[] }>("/api/kbs"),
      apiFetch<{ tools: ToolItem[] }>("/api/tools"),
    ]);
    setPersonas(pRes.personas);
    setConversations(cRes.conversations);
    setKbs(kRes.kbs);
    setTools(tRes.tools);
    setActivePersonaId((prev) =>
      pRes.personas.some((p) => p.id === prev) ? prev : pRes.personas[0]?.id || ""
    );
  }, []);

  useEffect(() => {
    apiFetch<{ user: UserInfo }>("/api/auth/me")
      .then((res) => {
        setUser(res.user);
      })
      .catch(() => setUser(null))
      .finally(() => setCheckingAuth(false));
  }, []);

  useEffect(() => {
    if (user) {
      loadWorkspaceData().catch(() => {});
    }
  }, [user, loadWorkspaceData]);

  const openConversation = async (convId: string) => {
    const reqId = ++openReqRef.current;
    setTab("voice");
    try {
      const res = await apiFetch<{ conversation: ConversationItem; messages: any[] }>(
        `/api/conversations/${convId}/messages`
      );
      if (reqId !== openReqRef.current) return;
      if (res.conversation?.persona_id) {
        setActivePersonaId(res.conversation.persona_id);
      }
      setActiveConvId(convId);
      setConvMessages(
        res.messages.map((m) => ({
          id: m.id,
          role: m.role === "user" ? "user" : "assistant",
          content: m.content,
          route: m.metadata?.route,
          model: m.metadata?.model,
          tools: m.metadata?.tool_events,
          cancelled: m.metadata?.cancelled,
        }))
      );
    } catch {
      // ignore failed conversation load so current view stays intact
    }
  };

  const newConversation = async () => {
    const reqId = ++openReqRef.current;
    try {
      const res = await apiFetch<{ conversation: ConversationItem }>("/api/conversations", {
        method: "POST",
        body: JSON.stringify({ persona_id: activePersonaId || null, title: "新全双工对话" }),
      });
      if (reqId !== openReqRef.current) return;
      setConversations((prev) => [res.conversation, ...prev]);
      setActiveConvId(res.conversation.id);
      setConvMessages([]);
      setTab("voice");
    } catch {
      // ignore
    }
  };

  const logout = async () => {
    try {
      await apiFetch("/api/auth/logout", { method: "POST" });
    } catch {
      // always clear local session state even if network call fails
    } finally {
      openReqRef.current++;
      setUser(null);
      setPersonas([]);
      setActivePersonaId("");
      setConversations([]);
      setActiveConvId(null);
      setConvMessages([]);
      setKbs([]);
      setTools([]);
      setTab("voice");
    }
  };

  if (checkingAuth) {
    return (
      <div className="min-h-screen bg-slate-950 flex items-center justify-center text-slate-400 text-sm">
        正在连接 AIRE 服务...
      </div>
    );
  }

  if (!user) {
    return <AuthView onSuccess={(u) => setUser(u)} />;
  }

  const activePersona = personas.find((p) => p.id === activePersonaId) || personas[0] || null;

  return (
    <div className="h-screen w-screen overflow-hidden bg-slate-950 text-slate-100 flex">
      {/* Left Navigation Sidebar */}
      <aside className="w-60 shrink-0 border-r border-slate-800/80 bg-slate-950 flex flex-col">
        <div className="h-14 px-4 border-b border-slate-800/80 flex items-center gap-2.5">
          <div className="h-8 w-8 rounded-lg bg-gradient-to-br from-indigo-500 to-cyan-500 flex items-center justify-center">
            <Mic className="w-4 h-4 text-white" />
          </div>
          <div className="min-w-0">
            <div className="text-sm font-semibold tracking-tight truncate">AIRE</div>
            <div className="text-[10px] text-slate-500">SmartTurn · Qwen3.5 · Embodied</div>
          </div>
        </div>

        {/* Main Nav */}
        <nav className="p-2.5 space-y-1 border-b border-slate-800/70">
          {[
            { id: "voice", label: "全双工语音对话", icon: Mic },
            { id: "personas", label: "性格与音色工坊", icon: Sparkles },
            { id: "kb", label: "知识库管理", icon: BookOpen },
            { id: "memory", label: "长期记忆库", icon: Brain },
            { id: "tools", label: "工具 · MCP · 编排", icon: Wrench },
            { id: "settings", label: "系统设置 · 声纹 · 具身", icon: Settings },
          ].map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setTab(item.id as NavTab)}
                className={`w-full px-3 py-2 rounded-xl text-xs font-medium flex items-center gap-2.5 transition ${
                  active
                    ? "bg-indigo-600/20 text-indigo-200 border border-indigo-500/30"
                    : "text-slate-400 hover:text-slate-100 hover:bg-slate-900 border border-transparent"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Conversation History */}
        <div className="flex-1 flex flex-col min-h-0 p-2.5">
          <div className="flex items-center justify-between px-1.5 mb-2">
            <span className="text-[11px] font-medium text-slate-500 uppercase">最近会话</span>
            <button
              onClick={newConversation}
              className="p-1 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white"
              title="新建对话"
            >
              <MessageSquarePlus className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="flex-1 overflow-y-auto space-y-1">
            {conversations.map((c) => (
              <div
                key={c.id}
                onClick={() => openConversation(c.id)}
                className={`group px-2.5 py-2 rounded-lg text-xs cursor-pointer flex items-center justify-between transition ${
                  activeConvId === c.id && tab === "voice"
                    ? "bg-slate-800/90 text-white"
                    : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
                }`}
              >
                <span className="truncate flex-1">{c.title}</span>
                <button
                  onClick={async (e) => {
                    e.stopPropagation();
                    try {
                      await apiFetch(`/api/conversations/${c.id}`, { method: "DELETE" });
                      setConversations((prev) => prev.filter((x) => x.id !== c.id));
                      if (activeConvId === c.id) {
                        openReqRef.current++;
                        setActiveConvId(null);
                        setConvMessages([]);
                      }
                    } catch {
                      // ignore
                    }
                  }}
                  className="opacity-0 group-hover:opacity-100 p-0.5 text-slate-500 hover:text-rose-400"
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </div>
            ))}
          </div>
        </div>

        {/* User Footer */}
        <div className="p-3 border-t border-slate-800/80 flex items-center justify-between">
          <div className="min-w-0">
            <div className="text-xs font-medium text-slate-200 truncate">{user.display_name}</div>
            <div className="text-[10px] text-slate-500">{user.role === "admin" ? "管理员" : "成员"}</div>
          </div>
          <button
            onClick={logout}
            title="退出登录"
            className="p-2 rounded-lg text-slate-400 hover:text-rose-300 hover:bg-slate-900"
          >
            <LogOut className="w-4 h-4" />
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="flex-1 min-w-0 h-full overflow-hidden">
        <div className={tab === "voice" ? "h-full" : "hidden"}>
          <VoiceStage
            personas={personas}
            activePersona={activePersona}
            conversationId={activeConvId}
            initialMessages={convMessages}
            onSwitchPersona={(pid) => setActivePersonaId(pid)}
            onConversationReady={(cid) => {
              setActiveConvId(cid);
              apiFetch<{ conversations: ConversationItem[] }>("/api/conversations")
                .then((r) => setConversations(r.conversations))
                .catch(() => {});
            }}
          />
        </div>
        {tab === "personas" && (
          <PersonaStudio personas={personas} kbs={kbs} tools={tools} onChanged={loadWorkspaceData} />
        )}
        {tab === "kb" && <KnowledgeBaseView kbs={kbs} onChanged={loadWorkspaceData} />}
        {tab === "memory" && <MemoryView personas={personas} />}
        {tab === "tools" && <ToolsStudio user={user} tools={tools} onToolsChanged={loadWorkspaceData} />}
        {tab === "settings" && <SettingsView user={user} onUserUpdated={setUser} />}
      </main>
    </div>
  );
};

export default App;
