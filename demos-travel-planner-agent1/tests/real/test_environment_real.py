from __future__ import annotations

import time
import unittest

import redis

from agent.clients import llm, map_geocode_detail
from core.settings import settings
from emotion.rag_plugins import get_rag_plugin, list_plugins
from emotion.rag_plugins.modular_rag.bridge import modular_rag_root
from tests.real.helpers import elapsed_ms, require_env


class RealEnvironmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        require_env(
            [
                "DASHSCOPE_API_KEY",
                "QWEN_BASE_URL",
                "QWEN_MODEL",
                "TAVILY_API_KEY",
                "AMAP_API_KEY",
                "EMOTION_RAG_PLUGIN",
                "REDIS_URL",
            ]
        )

    def test_required_settings_are_loaded(self) -> None:
        self.assertTrue(settings.dashscope_api_key)
        self.assertTrue(settings.tavily_api_key)
        self.assertTrue(settings.redis_url)
        self.assertTrue(modular_rag_root().exists())
        self.assertIn("modular_rag", list_plugins())

    def test_redis_modular_rag_amap_and_qwen_are_reachable(self) -> None:
        start = time.perf_counter()

        redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        self.assertTrue(redis_client.ping())

        # MODULAR-RAG 根目录可达；集合可能尚未 ingest（exists 可为 False）
        self.assertTrue(modular_rag_root().exists())
        _ = get_rag_plugin().collection_exists()

        geocode = map_geocode_detail("杭州湖滨")
        self.assertIsNotNone(geocode)
        assert geocode is not None
        self.assertGreaterEqual(float(geocode["lat"]), -90)
        self.assertLessEqual(float(geocode["lat"]), 90)
        self.assertGreaterEqual(float(geocode["lon"]), -180)
        self.assertLessEqual(float(geocode["lon"]), 180)

        response = llm.invoke("请只回复：真实环境连通。")
        self.assertIn("真实环境", str(response.content))

        print(f"[real-test] environment elapsed_ms={elapsed_ms(start)}")


if __name__ == "__main__":
    unittest.main()
