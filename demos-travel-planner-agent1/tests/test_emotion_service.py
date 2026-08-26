from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableGenerator, RunnableLambda

from emotion.service import EmotionRagService


class FakeHistory:
    messages: list[object] = []

    def add_messages(self, _messages: list[object]) -> None:
        pass


class EmotionRagServiceTest(unittest.TestCase):
    def test_rag_chain_assigns_retrieved_documents_to_context(self) -> None:
        documents = [Document(page_content="retrieved content", metadata={"book_name": "测试书籍"})]
        seen_queries: list[str] = []
        seen_inputs: list[dict[str, object]] = []

        fake_retriever = RunnableLambda(lambda query: seen_queries.append(query) or documents)
        fake_stuff_chain = RunnableLambda(lambda inputs: seen_inputs.append(inputs) or "answer")
        service = EmotionRagService()

        with (
            patch("emotion.service.create_llm", return_value=object()),
            patch("emotion.service.create_stuff_documents_chain", return_value=fake_stuff_chain) as stuff_factory,
            patch("emotion.service.create_multi_query_retriever", return_value=fake_retriever) as retriever_factory,
            patch("emotion.service.chat_history", return_value=FakeHistory()),
        ):
            chain = service._rag_chain_with_history()
            result = chain.invoke({"input": "关系问题"}, config={"configurable": {"session_id": "test"}})

        self.assertEqual(result, "answer")
        self.assertEqual(seen_queries, ["关系问题"])
        self.assertEqual(seen_inputs[0]["context"], documents)
        self.assertEqual(seen_inputs[0]["context"][0].metadata, {"book_name": "测试书籍"})
        self.assertEqual(seen_inputs[0]["input"], "关系问题")
        retriever_factory.assert_called_once_with(service.similarity_top_k)
        stuff_factory.assert_called_once()

    def test_rag_chain_preserves_stuff_chain_streaming_chunks(self) -> None:
        def stream_answer(_inputs: object):
            yield "a"
            yield "b"

        fake_retriever = RunnableLambda(lambda _query: [])
        fake_stuff_chain = RunnableGenerator(stream_answer)
        service = EmotionRagService()

        with (
            patch("emotion.service.create_llm", return_value=object()),
            patch("emotion.service.create_stuff_documents_chain", return_value=fake_stuff_chain),
            patch("emotion.service.create_multi_query_retriever", return_value=fake_retriever),
            patch("emotion.service.chat_history", return_value=FakeHistory()),
        ):
            chain = service._rag_chain_with_history()
            chunks = list(chain.stream({"input": "关系问题"}, config={"configurable": {"session_id": "test"}}))

        self.assertEqual(chunks, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
