/** 前端登录态：JWT + 用户信息持久化。 */

const TOKEN_KEY = "date-assistant-auth-token";
const USER_KEY = "date-assistant-auth-user";

export type AuthUser = {
  userId: string;
  username: string;
};

export type AuthSession = AuthUser & {
  token: string;
};

/** 读取当前登录会话；未登录返回 null。 */
export function getAuthSession(): AuthSession | null {
  if (typeof localStorage === "undefined") return null;
  const token = localStorage.getItem(TOKEN_KEY);
  const raw = localStorage.getItem(USER_KEY);
  if (!token || !raw) return null;
  try {
    const user = JSON.parse(raw) as AuthUser;
    if (!user.userId || !user.username) return null;
    return { token, userId: user.userId, username: user.username };
  } catch {
    return null;
  }
}

/** 写入登录会话。 */
export function setSession(session: AuthSession): void {
  if (typeof localStorage === "undefined") return;
  localStorage.setItem(TOKEN_KEY, session.token);
  localStorage.setItem(
    USER_KEY,
    JSON.stringify({ userId: session.userId, username: session.username }),
  );
}

/** 清除登录会话（退出）。 */
export function clearSession(): void {
  if (typeof localStorage === "undefined") return;
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
}

/** 仅返回已登录用户；游客为 null。 */
export function getAuthUser(): AuthUser | null {
  const session = getAuthSession();
  if (!session) return null;
  return { userId: session.userId, username: session.username };
}

/** 构造带 Authorization 的请求头（有 token 时）。 */
export function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  const session = getAuthSession();
  if (session?.token) {
    headers.Authorization = `Bearer ${session.token}`;
  }
  return headers;
}
