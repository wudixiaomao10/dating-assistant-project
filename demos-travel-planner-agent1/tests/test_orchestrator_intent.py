"""orchestrator 意图识别单元测试。"""

from __future__ import annotations

import unittest

from orchestrator.intent import _rule_based_intent, classify_intent


class IntentClassificationTest(unittest.TestCase):
    """验证规则路由能覆盖口语化出行表达。"""

    def test_rule_based_matches_sanya_travel(self) -> None:
        """「想去海南三亚玩」应被规则识别为约会规划。"""
        self.assertEqual(_rule_based_intent("想去海南三亚玩"), "date")

    def test_rule_based_matches_weekend_play(self) -> None:
        """周末去哪玩类表达应走约会规划。"""
        self.assertEqual(_rule_based_intent("周末去哪玩"), "date")


if __name__ == "__main__":
    unittest.main()
