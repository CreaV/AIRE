import React, { useEffect, useState } from "react";
import { Mic, ShieldCheck, Sparkles } from "lucide-react";
import { apiFetch, UserInfo } from "../api/client";

interface Props {
  onSuccess: (user: UserInfo) => void;
}

export const AuthView: React.FC<Props> = ({ onSuccess }) => {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [bootstrap, setBootstrap] = useState<{ has_users: boolean; registration_mode: string }>({
    has_users: true,
    registration_mode: "open",
  });
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [inviteCode, setInviteCode] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    apiFetch<{ has_users: boolean; registration_mode: string }>("/api/auth/bootstrap")
      .then((res) => {
        setBootstrap(res);
        if (!res.has_users) setMode("register");
      })
      .catch(() => {});
  }, []);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const endpoint = mode === "login" ? "/api/auth/login" : "/api/auth/register";
      const body =
        mode === "login"
          ? { username, password }
          : { username, password, display_name: displayName || username, invite_code: inviteCode };
      const res = await apiFetch<{ user: UserInfo }>(endpoint, {
        method: "POST",
        body: JSON.stringify(body),
      });
      onSuccess(res.user);
    } catch (err: any) {
      setError(err.message || "操作失败");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-[radial-gradient(ellipse_at_top,_rgba(99,102,241,0.18),_transparent_55%),_#020617] p-4">
      <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900/80 backdrop-blur-xl p-8 shadow-2xl">
        <div className="flex items-center gap-3 mb-6">
          <div className="h-11 w-11 rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-500 flex items-center justify-center shadow-lg shadow-indigo-500/25">
            <Mic className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-white">AIRE</h1>
            <p className="text-xs text-slate-400">Full-Duplex Voice · TurnGate · Embodied Agent Platform</p>
          </div>
        </div>

        {!bootstrap.has_users && (
          <div className="mb-5 rounded-xl border border-indigo-500/30 bg-indigo-500/10 px-3.5 py-2.5 text-xs text-indigo-200 flex items-start gap-2">
            <ShieldCheck className="w-4 h-4 shrink-0 mt-0.5 text-indigo-400" />
            <span>首次初始化：注册的第一个账号将自动成为系统管理员，并预置 4 套全双工定制性格。</span>
          </div>
        )}

        <div className="flex gap-1 rounded-xl bg-slate-950/70 p-1 mb-6 border border-slate-800">
          <button
            type="button"
            onClick={() => setMode("login")}
            className={`flex-1 py-2 text-sm rounded-lg font-medium transition ${
              mode === "login" ? "bg-indigo-600 text-white shadow" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            登录
          </button>
          <button
            type="button"
            disabled={bootstrap.has_users && bootstrap.registration_mode === "admin_only"}
            onClick={() => setMode("register")}
            className={`flex-1 py-2 text-sm rounded-lg font-medium transition disabled:opacity-40 ${
              mode === "register" ? "bg-indigo-600 text-white shadow" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            {bootstrap.has_users ? "注册账号" : "创建管理员"}
          </button>
        </div>

        <form onSubmit={submit} className="space-y-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1.5">用户名</label>
            <input
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              required
              placeholder="例如 admin"
              className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-indigo-500"
            />
          </div>

          {mode === "register" && (
            <div>
              <label className="block text-xs text-slate-400 mb-1.5">显示昵称（可选）</label>
              <input
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder="用于界面展示"
                className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-indigo-500"
              />
            </div>
          )}

          <div>
            <label className="block text-xs text-slate-400 mb-1.5">密码</label>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
              minLength={6}
              placeholder="至少 6 位"
              className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-indigo-500"
            />
          </div>

          {mode === "register" && bootstrap.has_users && bootstrap.registration_mode === "invite" && (
            <div>
              <label className="block text-xs text-slate-400 mb-1.5">邀请码</label>
              <input
                value={inviteCode}
                onChange={(e) => setInviteCode(e.target.value)}
                required
                placeholder="联系管理员获取邀请码"
                className="w-full rounded-xl bg-slate-950 border border-slate-800 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-indigo-500"
              />
            </div>
          )}

          {error && (
            <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-xl bg-gradient-to-r from-indigo-600 to-cyan-600 hover:from-indigo-500 hover:to-cyan-500 py-2.5 text-sm font-medium text-white shadow-lg shadow-indigo-500/20 flex items-center justify-center gap-2 transition disabled:opacity-60"
          >
            <Sparkles className="w-4 h-4" />
            {loading ? "请稍候..." : mode === "login" ? "进入全双工工作台" : "注册并进入"}
          </button>
        </form>
      </div>
    </div>
  );
};
