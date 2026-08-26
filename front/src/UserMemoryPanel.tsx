import { useCallback, useEffect, useState } from "react";

import { fetchUserMemories, type UserMemoryItem } from "./api";

type UserMemoryPanelProps = {
  userId: string;
  refreshKey?: number;
  isDark?: boolean;
};

const SOURCE_LABEL: Record<string, string> = {
  date: "约会",
  emotion: "咨询",
};

/**
 * 侧边栏「我的记忆」面板：展示当前 userId 的跨会话长期记忆。
 */
export function UserMemoryPanel({ userId, refreshKey = 0, isDark = true }: UserMemoryPanelProps) {
  const [memories, setMemories] = useState<UserMemoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadMemories = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchUserMemories(userId);
      setMemories(data.memories);
    } catch (e) {
      setMemories([]);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [userId]);

  useEffect(() => {
    void loadMemories();
  }, [loadMemories, refreshKey]);

  const borderClass = isDark ? "border-zinc-800" : "border-zinc-200";
  const titleClass = isDark ? "text-zinc-400" : "text-zinc-600";
  const itemClass = isDark ? "text-zinc-300" : "text-zinc-700";
  const metaClass = isDark ? "text-zinc-600" : "text-zinc-400";
  const emptyClass = isDark ? "text-zinc-600" : "text-zinc-500";

  return (
    <div className={`rounded-lg border ${borderClass} p-3`}>
      <div className="mb-2 flex items-center justify-between gap-2">
        <span className={`text-xs font-medium ${titleClass}`}>我的记忆（跨会话）</span>
        <button
          type="button"
          onClick={() => void loadMemories()}
          disabled={loading}
          className={
            isDark
              ? "text-[10px] text-zinc-500 hover:text-zinc-300 disabled:opacity-40"
              : "text-[10px] text-zinc-500 hover:text-zinc-700 disabled:opacity-40"
          }
        >
          刷新
        </button>
      </div>

      {loading ? <p className={`text-xs ${emptyClass}`}>加载中...</p> : null}

      {!loading && error ? (
        <p className={`text-xs ${isDark ? "text-red-400" : "text-red-600"}`}>{error}</p>
      ) : null}

      {!loading && !error && memories.length === 0 ? (
        <p className={`text-xs leading-5 ${emptyClass}`}>
          暂无长期记忆。完成一次约会规划或情感咨询后，系统会自动记住你的偏好。
        </p>
      ) : null}

      {!loading && memories.length > 0 ? (
        <ul className="max-h-40 space-y-2 overflow-y-auto pr-1">
          {memories.map((item) => (
            <li key={`${item.source}-${item.key}`} className={`text-xs leading-5 ${itemClass}`}>
              <span className={metaClass}>[{SOURCE_LABEL[item.source] ?? item.source}] </span>
              {item.value}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
