import { authHeaders } from "./auth";

const configuredApiBase = import.meta.env.VITE_API_BASE_URL;
if (!configuredApiBase) {
  throw new Error("VITE_API_BASE_URL is required");
}
// 去掉末尾斜杠，供内部和外部统一拼接路径使用
export const apiBase = configuredApiBase.replace(/\/+$/, "");

export type GraphValues = Record<string, unknown>;

export type RunBody = {
  threadId: string;
  userId?: string;
  input?: Record<string, unknown> | null;
  command?: { resume?: unknown };
};

export type UserMemoryItem = {
  key: string;
  value: string;
  source: string;
  updatedAt: string;
};

export type UserMemoryResponse = {
  userId: string;
  memories: UserMemoryItem[];
};

export type AuthResponse = {
  token: string;
  userId: string;
  username: string;
};

export type MeResponse = {
  userId: string;
  username: string;
};

export type PlanStreamEvent =
  | { type: "node"; name: string }
  | { type: "interrupt"; value: unknown; values?: GraphValues; interrupted: true }
  | { type: "final"; values: GraphValues; interrupted: false }
  | { type: "error"; message: string };

export type InvokeRunResponse = {
  interrupted: boolean;
  interruptValue?: unknown;
  nodes?: string[];
  values?: GraphValues;
  error?: string;
};

export type EmotionReport = {
  reportId: string;
  downloadUrl: string;
  filename: string;
};

export type EmotionStreamEvent =
  | { type: "ready" }
  | { type: "delta"; text: string }
  | ({ type: "report" } & EmotionReport)
  | { type: "done" }
  | { type: "error"; message: string };

export type UnifiedChatEvent =
  | { type: "ready" }
  | {
      type: "intent";
      intent: "date" | "emotion" | "direct";
      label: string;
      reason?: string;
    }
  | { type: "rag_route"; useRag: boolean; label: string; reason?: string }
  | { type: "node"; name: string }
  | { type: "delta"; text: string }
  | ({ type: "report" } & EmotionReport)
  | { type: "interrupt"; value: unknown; values?: GraphValues; interrupted: true }
  | { type: "final"; values: GraphValues; interrupted: false }
  | { type: "awaiting_date"; interrupted: true }
  | { type: "done" }
  | { type: "error"; message: string };

function errorMessage(data: unknown, status: number): string {
  if (data && typeof data === "object" && "detail" in data) {
    const detail = (data as { detail?: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return JSON.stringify(detail);
  }
  if (data && typeof data === "object" && "error" in data) {
    const err = (data as { error?: unknown }).error;
    if (typeof err === "string") return err;
  }
  return `HTTP ${status}`;
}

export async function register(body: {
  username: string;
  password: string;
}): Promise<AuthResponse> {
  const r = await fetch(`${apiBase}/api/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(errorMessage(data, r.status));
  return data as AuthResponse;
}

export async function login(body: {
  username: string;
  password: string;
}): Promise<AuthResponse> {
  const r = await fetch(`${apiBase}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(errorMessage(data, r.status));
  return data as AuthResponse;
}

export async function fetchMe(): Promise<MeResponse> {
  const r = await fetch(`${apiBase}/api/auth/me`, {
    headers: authHeaders(),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(errorMessage(data, r.status));
  return data as MeResponse;
}

export async function createThread(): Promise<{ threadId: string }> {
  const r = await fetch(`${apiBase}/api/date/threads`, {
    method: "POST",
    headers: authHeaders(),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(errorMessage(data, r.status));
  return data;
}

export async function fetchThreadState(
  threadId: string,
): Promise<{ values: GraphValues }> {
  const r = await fetch(`${apiBase}/api/date/threads/${encodeURIComponent(threadId)}/state`, {
    headers: authHeaders(),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(errorMessage(data, r.status));
  return data;
}

async function postRun(path: string, body: unknown, signal?: AbortSignal): Promise<Response> {
  const r = await fetch(`${apiBase}${path}`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(body),
    signal,
  });

  if (!r.ok) {
    const t = await r.text();
    throw new Error(t || `Run failed: ${r.status}`);
  }
  return r;
}

async function parseSse<T extends { type: string }>(
  response: Response,
  onEvent: (ev: T) => void,
): Promise<{ interrupted: boolean }> {
  const reader = response.body?.getReader();
  if (!reader) throw new Error("No response body");

  const decoder = new TextDecoder();
  let buffer = "";
  let interrupted = false;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const block of parts) {
      const line = block.trim();
      if (!line.startsWith("data:")) continue;
      const json = line.slice(5).trim();
      try {
        const ev = JSON.parse(json) as T;
        onEvent(ev);
        if (ev.type === "interrupt") interrupted = true;
      } catch {
        /* ignore malformed SSE blocks */
      }
    }
  }

  return { interrupted };
}

/** POST /api/date/runs/stream-plan: node events plus final graph state. */
export async function streamPlanRun(
  body: RunBody,
  onEvent: (ev: PlanStreamEvent) => void,
  signal?: AbortSignal,
): Promise<{ interrupted: boolean }> {
  const r = await postRun("/api/date/runs/stream-plan", body, signal);
  return parseSse<PlanStreamEvent>(r, onEvent);
}

/** POST /api/date/runs/invoke: non-streaming graph run. */
export async function invokeRun(body: RunBody, signal?: AbortSignal): Promise<InvokeRunResponse> {
  const r = await postRun("/api/date/runs/invoke", body, signal);
  const data = (await r.json()) as InvokeRunResponse;
  if (data.error) throw new Error(data.error);
  return data;
}

export async function buildEmotionIndexes(
  bookName?: string,
): Promise<{ result: Record<string, unknown> }> {
  const r = await postRun("/api/emotion/indexes/build", bookName ? { book_name: bookName } : {});
  return r.json();
}

export type EmotionThreadSummary = {
  threadId: string;
  title: string;
  createdAt: string;
  updatedAt: string;
};

export type EmotionMessage = {
  role: "user" | "assistant";
  content: string;
};

export async function createEmotionThread(
  userId?: string,
): Promise<{ threadId: string }> {
  const r = await fetch(`${apiBase}/api/emotion/threads`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ userId: userId || undefined }),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(errorMessage(data, r.status));
  return data;
}

/** GET /api/emotion/threads: 列出当前用户的历史会话。 */
export async function listEmotionThreads(userId: string): Promise<{
  userId: string;
  threads: EmotionThreadSummary[];
}> {
  const qs = new URLSearchParams({ userId });
  const r = await fetch(`${apiBase}/api/emotion/threads?${qs}`, {
    headers: authHeaders(),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(errorMessage(data, r.status));
  return data as { userId: string; threads: EmotionThreadSummary[] };
}

/** GET /api/emotion/threads/{id}/messages: 读取历史消息以继续会话。 */
export async function fetchEmotionThreadMessages(
  threadId: string,
  userId: string,
): Promise<{ threadId: string; messages: EmotionMessage[] }> {
  const qs = new URLSearchParams({ userId });
  const r = await fetch(
    `${apiBase}/api/emotion/threads/${encodeURIComponent(threadId)}/messages?${qs}`,
    { headers: authHeaders() },
  );
  const data = await r.json();
  if (!r.ok) throw new Error(errorMessage(data, r.status));
  return data as { threadId: string; messages: EmotionMessage[] };
}

export async function streamEmotionChat(
  body: { threadId: string; userId?: string; message: string },
  onEvent: (ev: EmotionStreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const r = await fetch(`${apiBase}/api/emotion/chat/stream`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(body),
    signal,
  });

  if (!r.ok) {
    const t = await r.text();
    throw new Error(t || `Emotion chat failed: ${r.status}`);
  }
  await parseSse<EmotionStreamEvent>(r, onEvent);
}

export async function createUnifiedThread(): Promise<{ threadId: string }> {
  const r = await fetch(`${apiBase}/api/chat/threads`, {
    method: "POST",
    headers: authHeaders(),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(errorMessage(data, r.status));
  return data;
}

/** POST /api/chat/stream: 自动识别意图并流式回复。 */
export async function streamUnifiedChat(
  body: { threadId: string; userId?: string; message: string },
  onEvent: (ev: UnifiedChatEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const r = await fetch(`${apiBase}/api/chat/stream`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(body),
    signal,
  });

  if (!r.ok) {
    const t = await r.text();
    throw new Error(t || `Unified chat failed: ${r.status}`);
  }
  await parseSse<UnifiedChatEvent>(r, onEvent);
}

/** GET /api/memory/users/{userId}: 查询跨会话长期记忆。 */
export async function fetchUserMemories(userId: string): Promise<UserMemoryResponse> {
  const r = await fetch(`${apiBase}/api/memory/users/${encodeURIComponent(userId)}`, {
    headers: authHeaders(),
  });
  const data = (await r.json()) as UserMemoryResponse & { detail?: string };
  if (!r.ok) throw new Error(errorMessage(data, r.status));
  return data;
}
