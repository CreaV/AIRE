/** Typed REST API client for AIRE backend. */

export async function apiFetch<T = any>(path: string, init: RequestInit = {}): Promise<T> {
  const isForm = init.body instanceof FormData;
  const headers: Record<string, string> = {
    ...(isForm ? {} : { "Content-Type": "application/json" }),
    ...(init.headers as Record<string, string> | undefined),
  };
  const res = await fetch(path, {
    credentials: "include",
    ...init,
    headers,
  });
  if (!res.ok) {
    let msg = `请求失败 (${res.status})`;
    try {
      const err = await res.json();
      if (Array.isArray(err.detail)) {
        msg = err.detail
          .map((d: any) => {
            if (typeof d === "string") return d;
            const loc = Array.isArray(d?.loc) ? d.loc.slice(1).join(".") : "";
            return `${loc || "参数"}: ${d?.msg || JSON.stringify(d)}`;
          })
          .join("；");
      } else if (typeof err.detail === "string" && err.detail) {
        msg = err.detail;
      } else if (typeof err.message === "string" && err.message) {
        msg = err.message;
      }
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) {
    return (await res.json()) as T;
  }
  return (await res.blob()) as unknown as T;
}

export interface UserInfo {
  id: string;
  username: string;
  display_name: string;
  role: "admin" | "user";
  is_active: boolean;
  llm_config: Record<string, any>;
}

export interface PersonaItem {
  id: string;
  name: string;
  avatar: string;
  color: string;
  description: string;
  is_default: boolean;
  system_prompt: string;
  traits: {
    conciseness?: number;
    colloquial?: number;
    humor?: number;
    proactivity?: number;
    tags?: string[];
  };
  voice_id: string;
  has_custom_voice: boolean;
  voice_ref_text: string;
  voice_language: string;
  jev_config: {
    barge_in_sensitivity?: number;
    pause_patience?: number;
    fillers?: string[];
  };
  bound_kb_ids: string[];
  allowed_tools: string[];
  share_user_profile_memory: boolean;
}

export interface ConversationItem {
  id: string;
  persona_id: string | null;
  title: string;
  working_summary: string;
  updated_at?: string;
}

export interface KBItem {
  id: string;
  name: string;
  description: string;
  doc_count: number;
  chunk_count: number;
}

export interface MemoryEntry {
  id: string;
  persona_id: string | null;
  scope: "global" | "persona";
  tier: string;
  category: string;
  content: string;
  importance: number;
  pinned: boolean;
  updated_at?: string;
}

export interface ToolItem {
  name: string;
  description: string;
  source: string;
  require_confirm: boolean;
  enabled: boolean;
  is_global: boolean;
  parameters: Record<string, any>;
  metadata: Record<string, any>;
}
