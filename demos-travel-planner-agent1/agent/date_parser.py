"""中文日期解析模块。

用户在对话里往往说的是“今天/明天/本周六/下周末/6月18日”这类自然语言日期，
本模块借助 JioNLP 把它们解析成标准的 ISO 日期（YYYY-MM-DD），并统一按“中国时区”作为基准。
"""

from __future__ import annotations  # 允许在类型提示中使用 date | None 等前向引用写法

from datetime import date, datetime, timedelta, timezone  # 日期/时间处理标准库
import re

import jionlp as jio  # JioNLP：中文自然语言日期解析库


# 固定为东八区（中国标准时间），保证相对日期（今天/明天）解析基准正确。
CHINA_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")  # 东八区时区对象
# 星期索引到中文名的映射，weekday() 返回 0=周一 ... 6=周日。
WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")  # 索引 0-6 对应周一到周日


def current_date_context() -> tuple[date, str]:  # 获取中国时区“今天”及中文星期
    """返回“当前中国时间”的今天日期和对应的中文星期。

    返回:
        (今天的 date 对象, 中文星期字符串)，供提示词告知模型日期基准。
    """
    today = datetime.now(CHINA_TZ).date()  # 取东八区当前时刻对应的日期
    return today, WEEKDAYS[today.weekday()]  # 返回 (日期对象, 中文星期名)


def resolve_date_text(date_text: str) -> str:  # 对外入口：自然语言日期 → ISO 字符串
    """把自然语言日期文本解析为 ISO 日期字符串。

    参数:
        date_text: 用户原始日期表达，如“下周六”“6月18日”。

    返回:
        形如 "2026-06-18" 的 ISO 日期字符串。

    异常:
        ValueError: 当文本为空或无法可靠解析时抛出，交由上层节点追问用户。
    """
    text = date_text.strip()  # 去掉首尾空白
    if not text:  # 空字符串无法解析
        raise ValueError("没有可靠识别约会日期，请提供明确日期或常见相对日期说法。")  # 空输入直接失败

    parsed = _resolve_date_with_jionlp(text)  # 调用 JioNLP 内部解析
    if parsed is None:  # 解析失败时向上层抛出友好错误
        raise ValueError("没有可靠识别约会日期，请换一种更明确的说法，例如具体日期、今天、明天或下周六。")  # JioNLP 无法解析
    return parsed.isoformat()  # 转成 "YYYY-MM-DD" 字符串返回


def _resolve_date_with_jionlp(date_text: str) -> date | None:  # 内部：JioNLP 解析，失败返回 None
    """内部方法：调用 JioNLP 解析日期，失败时返回 None（不抛异常）。

    JioNLP `parse_time` 的典型返回结构：

        {
            "type": "time_point",
            "definition": "accurate",
            "time": ["2026-06-18 00:00:00", "2026-06-18 23:59:59"]
        }

    说明：
    - `time_base` 传入“当前时间戳”，用于把“下周六”等相对日期换算成绝对日期。
    - 我们只关心日期部分，所以取 time[0] 的前 10 位（YYYY-MM-DD）。
    """
    try:  # 调用 JioNLP，捕获库内部异常
        base = datetime.now(CHINA_TZ)  # 以当前中国时间为解析基准
        # time_base 用当前时间戳作为解析基准，保证相对日期正确。
        parsed = jio.parse_time(date_text, time_base=base.timestamp())  # 调用 JioNLP 解析
    except Exception:  # JioNLP 抛错时不向上传播
        # JioNLP 内部异常时不影响主流程，返回 None 让上层追问。
        return None  # 解析失败
    if not isinstance(parsed, dict):  # 返回结构异常则视为失败
        return None  # 非 dict 结构
    time_range = parsed.get("time")  # 取出时间区间列表，如 ["2026-06-18 00:00:00", "..."]
    if not isinstance(time_range, (list, tuple)) or not time_range:  # 必须是非空列表/元组
        return None  # time 字段无效
    first_value = str(time_range[0] or "").strip()  # 取区间起点并转为字符串
    # 至少要有 "YYYY-MM-DD" 这 10 个字符才算有效。
    if len(first_value) < 10:  # 日期部分长度不足
        return None  # 字符串太短
    try:  # 尝试把前 10 位解析为 date
        return date.fromisoformat(first_value[:10])  # 截取前 10 位转为 date 对象
    except ValueError:  # ISO 格式不合法
        return None  # 解析 date 失败


_TIME_RANGE_PATTERN = re.compile(
    r"(\d{1,2}):(\d{2})\s*[-~—–至到]\s*(\d{1,2}):(\d{2})"
)


def _format_hm(hour: int, minute: int) -> str:
    """格式化为 HH:MM。"""
    return f"{hour:02d}:{minute:02d}"


def _normalize_hm(hour: int, minute: int) -> tuple[int, int]:
    """校验小时/分钟范围。"""
    if hour < 0 or hour > 23 or minute < 0 or minute > 59:
        raise ValueError("时间格式无效")
    return hour, minute


def resolve_time_range_text(time_text: str, *, default_hours: int = 3) -> str:
    """把自然语言或 24 小时制时间解析为 'HH:MM-HH:MM'。

    支持：
    - 14:00-18:00 / 14:00到18:00
    - 下午三点 / 上午10点（单时刻默认延续 default_hours 小时，最晚到 22:00）
    """
    text = (time_text or "").strip()
    if not text:
        raise ValueError("没有识别到约会时间段，请补充时间，例如「下午三点」或「15:00-18:00」。")

    range_match = _TIME_RANGE_PATTERN.search(text)
    if range_match:
        sh, sm, eh, em = (int(range_match.group(i)) for i in range(1, 5))
        sh, sm = _normalize_hm(sh, sm)
        eh, em = _normalize_hm(eh, em)
        if eh * 60 + em <= sh * 60 + sm:
            raise ValueError("结束时间需晚于开始时间。")
        return f"{_format_hm(sh, sm)}-{_format_hm(eh, em)}"

    try:
        base = datetime.now(CHINA_TZ)
        parsed = jio.parse_time(text, time_base=base.timestamp())
    except Exception as exc:
        raise ValueError(
            "没有识别到约会时间段，请补充时间，例如「下午三点」或「15:00-18:00」。"
        ) from exc

    if not isinstance(parsed, dict):
        raise ValueError("没有识别到约会时间段，请换一种更明确的说法。")

    time_values = parsed.get("time")
    if not isinstance(time_values, (list, tuple)) or not time_values:
        raise ValueError("没有识别到约会时间段，请换一种更明确的说法。")

    start_raw = str(time_values[0] or "").strip()
    end_raw = str(time_values[-1] or "").strip() if len(time_values) > 1 else ""
    if len(start_raw) < 16:
        raise ValueError("没有识别到约会时间段，请换一种更明确的说法。")

    start_dt = datetime.fromisoformat(start_raw[:19])
    parsed_type = str(parsed.get("type") or "").strip()
    if end_raw and len(end_raw) >= 16:
        end_dt = datetime.fromisoformat(end_raw[:19])
        span_minutes = int((end_dt - start_dt).total_seconds() // 60)
        # JioNLP 对单时刻（如「下午三点」）常返回 time_point + 约 1 小时区间。
        if parsed_type == "time_point" or span_minutes <= 59:
            end_dt = start_dt + timedelta(hours=default_hours)
        elif end_dt <= start_dt:
            end_dt = start_dt + timedelta(hours=default_hours)
    else:
        end_dt = start_dt + timedelta(hours=default_hours)

    if end_dt.hour >= 22 and (end_dt.hour > 22 or end_dt.minute > 0):
        end_dt = end_dt.replace(hour=22, minute=0, second=0, microsecond=0)
    if end_dt <= start_dt:
        end_dt = start_dt + timedelta(hours=default_hours)

    return f"{_format_hm(start_dt.hour, start_dt.minute)}-{_format_hm(end_dt.hour, end_dt.minute)}"
