from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from agent.react_agent import AgentResult, ReactAgent
from agent.tools import agent_tools
from api.main import app
from api import router_chat
from rag.rag_service import RagSummarizeService


def test_rag_tool_returns_content_and_reference_artifact(monkeypatch):
    class FakeRagService:
        def rag_summarize(self, query):
            return "主刷建议 6-12 个月更换 [1]", ["[1] 维护保养.txt：主刷周期"]

    monkeypatch.setattr(agent_tools, "get_rag_service", lambda: FakeRagService())
    content, artifact = agent_tools.rag_summarize.func("主刷更换周期")

    assert content == "主刷建议 6-12 个月更换 [1]"
    assert artifact == {
        "references": ["[1] 维护保养.txt：主刷周期"],
        "search_query": "主刷更换周期",
    }


def test_agent_extracts_references_and_uses_ai_message():
    tool_message = ToolMessage(
        content="资料总结 [1]",
        tool_call_id="call-1",
        name="rag_summarize",
        artifact={"references": ["[1] 维护保养.txt：主刷每 6-12 个月更换"]},
    )
    ai_message = AIMessage(content="建议每 6-12 个月检查并更换主刷。[1]")

    assert ReactAgent._extract_final_answer([tool_message, ai_message]) == (
        "建议每 6-12 个月检查并更换主刷。[1]"
    )
    assert ReactAgent._extract_reference_docs([tool_message, ai_message]) == (
        "[1] 维护保养.txt：主刷每 6-12 个月更换",
    )


def test_rag_context_has_stable_reference_numbers():
    docs = [
        Document(page_content="低档约 50 分贝。", metadata={"source": "故障排除.txt"}),
        Document(page_content="最大吸力约 65 分贝。", metadata={"source": "选购指南.txt"}),
    ]

    context = RagSummarizeService._format_context(docs)

    assert "【参考资料1｜来源：故障排除.txt】" in context
    assert "【参考资料2｜来源：选购指南.txt】" in context


def test_agent_api_returns_tool_references(monkeypatch):
    class FakeAgent:
        def execute_with_references(self, question, history):
            return AgentResult(
                answer="主刷建议 6-12 个月更换。[1]",
                reference_docs=("[1] 维护保养.txt：主刷每 6-12 个月更换",),
            )

    monkeypatch.setattr(router_chat, "get_react_agent", lambda: FakeAgent())
    client = TestClient(app)

    response = client.post(
        "/chat/ask",
        json={
            "question": "主刷多久更换？",
            "session_id": "test-agent-references",
            "use_agent": True,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"].endswith("[1]")
    assert payload["reference_docs"] == [
        "[1] 维护保养.txt：主刷每 6-12 个月更换"
    ]


def test_rag_api_passes_rewritten_search_query(monkeypatch):
    captured = {}

    class FakeRag:
        def rag_summarize(self, question, k=None, search_query=None):
            captured.update(
                question=question,
                k=k,
                search_query=search_query,
            )
            return "回答内容 [1]", ["[1] 选购指南.txt：参考片段"]

    monkeypatch.setattr(router_chat, "get_rag_service", lambda: FakeRag())
    monkeypatch.setattr(
        router_chat,
        "build_retrieval_query",
        lambda question, history: "小户型扫拖机器人推荐",
    )
    client = TestClient(app)

    response = client.post(
        "/chat/ask",
        json={
            "question": "那推荐哪种？",
            "session_id": "test-rag-query",
            "top_k": 2,
            "use_agent": False,
        },
    )

    assert response.status_code == 200
    assert captured == {
        "question": "那推荐哪种？",
        "k": 2,
        "search_query": "小户型扫拖机器人推荐",
    }
    assert response.json()["reference_docs"] == ["[1] 选购指南.txt：参考片段"]
