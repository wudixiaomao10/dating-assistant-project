/**
 * 解析/拆分消息中的长期记忆块与正文。
 */
export type ParsedMemoryItem = {
  source: string;
  key: string;
  value: string;
};

export type SplitMessageResult = {
  body: string;
  memoryItems: ParsedMemoryItem[];
};

/** 从一行 `- [date] budget: 700元` 解析记忆条目。 */
function parseMemoryLine(line: string): ParsedMemoryItem | null {
  const match = line.trim().match(/^- \[(.+?)\]\s+([^:]+):\s*(.+)$/);
  if (!match) return null;
  return { source: match[1], key: match[2], value: match[3] };
}

/**
 * 拆分助手消息：提取长期记忆条目，返回干净正文。
 */
export function splitMessageMemory(text: string): SplitMessageResult {
  const header = "以下是该用户跨会话长期记忆";
  if (!text.includes(header)) {
    return { body: text, memoryItems: [] };
  }

  const lines = text.split("\n");
  if (!lines[0]?.includes(header)) {
    return { body: text, memoryItems: [] };
  }

  const memoryItems: ParsedMemoryItem[] = [];
  let index = 1;
  while (index < lines.length) {
    const line = lines[index].trim();
    if (!line) {
      index += 1;
      continue;
    }
    const parsed = parseMemoryLine(line);
    if (parsed) {
      memoryItems.push(parsed);
      index += 1;
      continue;
    }
    break;
  }

  while (index < lines.length && lines[index].trim() === "") {
    index += 1;
  }

  const body = lines.slice(index).join("\n").trim();
  return {
    body: body || text,
    memoryItems,
  };
}

/** 仅返回剥离记忆后的正文（兼容旧调用）。 */
export function stripMemoryBlockFromMessage(text: string): string {
  return splitMessageMemory(text).body;
}

/** 记忆来源中文标签。 */
export function memorySourceLabel(source: string): string {
  if (source === "date") return "约会";
  if (source === "emotion") return "咨询";
  return source;
}

/** 生成折叠条摘要，如「budget 等 5 条」。 */
export function memorySummary(items: ParsedMemoryItem[]): string {
  if (items.length === 0) return "长期记忆";
  if (items.length === 1) return items[0].key;
  return `${items[0].key} 等 ${items.length} 条`;
}
