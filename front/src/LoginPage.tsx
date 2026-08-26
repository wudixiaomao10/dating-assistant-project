import { useState } from "react";

import { login, register, type AuthResponse } from "./api";
import { setSession } from "./auth";

type LoginPageProps = {
  onBack: () => void;
  onSuccess: (session: AuthResponse) => void;
};

/**
 * 注册 / 登录页：用户名 + 密码。
 */
export function LoginPage({ onBack, onSuccess }: LoginPageProps) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async () => {
    const name = username.trim();
    const pwd = password;
    if (!name || !pwd) {
      setError("请输入用户名和密码");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const result =
        mode === "login"
          ? await login({ username: name, password: pwd })
          : await register({ username: name, password: pwd });
      setSession({
        token: result.token,
        userId: result.userId,
        username: result.username,
      });
      onSuccess(result);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#f5f0e8] text-stone-950">
      <main className="mx-auto flex min-h-screen max-w-md flex-col justify-center px-6 py-10">
        <button
          type="button"
          onClick={onBack}
          className="mb-8 self-start text-sm text-stone-600 hover:underline"
        >
          返回入口
        </button>

        <h1 className="text-3xl font-semibold tracking-tight">
          {mode === "login" ? "登录" : "注册"}
        </h1>
        <p className="mt-3 text-sm leading-6 text-stone-600">
          登录后长期记忆按账号隔离；也可以返回入口以游客身份继续使用。
        </p>

        <div className="mt-8 space-y-4 rounded-lg border border-stone-300 bg-white p-6 shadow-sm">
          <label className="block text-sm">
            <span className="mb-1.5 block text-stone-600">用户名</span>
            <input
              type="text"
              autoComplete="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              disabled={busy}
              placeholder="3-32 位字母、数字或下划线"
              className="w-full rounded-md border border-stone-300 px-3 py-2 text-sm outline-none focus:border-stone-900"
            />
          </label>

          <label className="block text-sm">
            <span className="mb-1.5 block text-stone-600">密码</span>
            <input
              type="password"
              autoComplete={mode === "login" ? "current-password" : "new-password"}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              disabled={busy}
              placeholder="至少 6 位"
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void submit();
                }
              }}
              className="w-full rounded-md border border-stone-300 px-3 py-2 text-sm outline-none focus:border-stone-900"
            />
          </label>

          {error ? (
            <p className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
              {error}
            </p>
          ) : null}

          <button
            type="button"
            onClick={() => void submit()}
            disabled={busy}
            className="w-full rounded-md bg-stone-950 px-3 py-2.5 text-sm font-medium text-white hover:bg-stone-800 disabled:opacity-40"
          >
            {busy ? "处理中..." : mode === "login" ? "登录" : "注册并登录"}
          </button>

          <button
            type="button"
            disabled={busy}
            onClick={() => {
              setMode((m) => (m === "login" ? "register" : "login"));
              setError(null);
            }}
            className="w-full text-center text-sm text-stone-600 hover:underline"
          >
            {mode === "login" ? "没有账号？去注册" : "已有账号？去登录"}
          </button>
        </div>
      </main>
    </div>
  );
}
