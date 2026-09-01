"""orchestrator HITL 回复分类单元测试。"""

from __future__ import annotations

import unittest

from orchestrator.date_hitl import classify_date_hitl_reply


class DateHitlReplyTest(unittest.TestCase):
    """验证等待补充信息时能区分「插问」与「补充字段」。"""

    def test_side_question_about_location(self) -> None:
        """「你知道三亚湾在哪里么」应视为临时插问。"""
        self.assertEqual(
            classify_date_hitl_reply("你知道三亚湾在哪里么"),
            "side_question",
        )

    def test_supply_date_and_time(self) -> None:
        """带日期和时间段的回复应 resume 约会图。"""
        self.assertEqual(
            classify_date_hitl_reply("这周六 14:00-18:00"),
            "supply",
        )


if __name__ == "__main__":
    unittest.main()
