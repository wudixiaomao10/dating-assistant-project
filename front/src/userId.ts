/** 浏览器端用户标识：游客 UUID 或登录账号 userId。 */

import { getAuthUser } from "./auth";

const GUEST_STORAGE_KEY = "date-assistant-user-id";

/**
 * 获取或创建游客 userId（匿名 localStorage UUID）。
 */
export function getGuestUserId(): string {
  if (typeof localStorage === "undefined") {
    return "anonymous";
  }
  let userId = localStorage.getItem(GUEST_STORAGE_KEY);
  if (!userId) {
    userId = crypto.randomUUID();
    localStorage.setItem(GUEST_STORAGE_KEY, userId);
  }
  return userId;
}

/**
 * 重置游客身份（仅影响未登录时的匿名 id）。
 */
export function resetGuestUserId(): string {
  const userId = crypto.randomUUID();
  if (typeof localStorage !== "undefined") {
    localStorage.setItem(GUEST_STORAGE_KEY, userId);
  }
  return userId;
}

/**
 * 业务用 userId：已登录用账号 id，否则用游客 id。
 */
export function resolveUserId(): string {
  const auth = getAuthUser();
  if (auth?.userId) return auth.userId;
  return getGuestUserId();
}

/** @deprecated 使用 resolveUserId；保留别名避免旧引用断裂。 */
export function getUserId(): string {
  return resolveUserId();
}

/** @deprecated 游客场景请用 resetGuestUserId。 */
export function resetUserId(): string {
  return resetGuestUserId();
}

/** 展示用短 id（前 8 位）。 */
export function shortId(id: string): string {
  return id.slice(0, 8);
}
