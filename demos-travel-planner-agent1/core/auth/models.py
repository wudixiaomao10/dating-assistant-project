"""认证模块共享的数据模型。"""

from __future__ import annotations

import re
from dataclasses import dataclass

USERNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_]{3,32}$")


@dataclass
class UserRecord:
    """用户账号记录（与存储后端无关的统一结构）。"""

    user_id: str
    username: str
    password_hash: str
    created_at: str


def normalize_username(username: str) -> str:
    """规范化并校验用户名格式。"""
    cleaned = (username or "").strip()
    if not USERNAME_PATTERN.fullmatch(cleaned):
        raise ValueError("用户名需为 3-32 位字母、数字或下划线")
    return cleaned
