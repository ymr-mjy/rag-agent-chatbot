"""ReAct Agent 构建、流式输出与引用提取。"""

from collections.abc import Iterator
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from agent.tools.agent_tools import (
    fetch_external_data,
    fill_context_for_report,
    get_current_month,
    get_user_id,
    get_user_location,
    get_weather,
    rag_summarize,
)
from agent.tools.middleware import log_before_model, monitor_tool, report_prompt_switch
from model.factory import chat_model
from utils.prompt_loader import load_system_prompt


@dataclass(frozen=True)
class AgentResult:
    """Agent 的最终回答与检索引用。"""

    answer: str
    reference_docs: tuple[str, ...] = ()


class ReactAgent:
    """封装 Agent 调用、消息组装和流式响应。"""

    def __init__(self) -> None:
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompt(),
            tools=[
                rag_summarize,
                get_weather,
                get_user_location,
                get_user_id,
                get_current_month,
                fetch_external_data,
                fill_context_for_report,
            ],
            middleware=[monitor_tool, log_before_model, report_prompt_switch],
        )

    @staticmethod
    def _build_messages(
        query: str,
        history: list[dict[str, str]] | None,
        max_history_messages: int = 10,
    ) -> list[dict[str, str]]:
        """组合最近对话历史与当前问题。"""
        messages = [
            {"role": item["role"], "content": item["content"]}
            for item in (history or [])
            if item.get("role") in {"user", "assistant"} and item.get("content")
        ]
        if max_history_messages > 0:
            messages = messages[-max_history_messages:]
        messages.append({"role": "user", "content": query})
        return messages

    @staticmethod
    def _chunk_text(chunk: object) -> str:
        """从字符串或内容块列表形式的消息中提取文本。"""
        content = getattr(chunk, "content", "")
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return ""

        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)

    def execute_stream(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        include_thinking: bool = True,
    ) -> Iterator[str]:
        """逐段输出模型文本，供 Streamlit 实时展示。"""
        input_state = {"messages": self._build_messages(query, history)}
        model_call_index = 0
        last_node: str | None = None

        stream = self.agent.stream(
            input_state,
            stream_mode="messages",
            context={"report": False},
        )
        for message_chunk, metadata in stream:
            node = metadata.get("langgraph_node")

            # 工具执行信息只用于内部状态，不作为聊天答案显示。
            if isinstance(message_chunk, ToolMessage) or node == "tools":
                last_node = node
                continue
            if node != "model":
                last_node = node
                continue

            # 模型从工具节点返回时开始生成最终回答，插入段落分隔。
            if last_node != "model":
                model_call_index += 1
                if model_call_index > 1 and include_thinking:
                    yield "\n\n"
            last_node = node

            # 关闭过程展示时，跳过工具调用前的首轮模型文本。
            if model_call_index <= 1 and not include_thinking:
                continue

            text = self._chunk_text(message_chunk)
            if text:
                yield text

    @staticmethod
    def _extract_final_answer(messages: list) -> str:
        """从消息列表末尾查找最后一条非空助手回答。"""
        for message in reversed(messages):
            if not isinstance(message, (AIMessage, AIMessageChunk)):
                continue
            content = ReactAgent._chunk_text(message).strip()
            if content:
                return content
        return ""

    @staticmethod
    def _extract_reference_docs(messages: list) -> tuple[str, ...]:
        """按出现顺序提取并去重 RAG 工具返回的引用。"""
        references: list[str] = []
        seen: set[str] = set()

        for message in messages:
            if not isinstance(message, ToolMessage):
                continue
            artifact = getattr(message, "artifact", None)
            if not isinstance(artifact, dict):
                continue
            candidates = artifact.get("references", [])
            if not isinstance(candidates, (list, tuple)):
                continue

            for candidate in candidates:
                reference = candidate.strip() if isinstance(candidate, str) else ""
                if reference and reference not in seen:
                    seen.add(reference)
                    references.append(reference)
        return tuple(references)

    def execute_with_references(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
    ) -> AgentResult:
        """执行 Agent 并返回回答与工具检索引用。"""
        input_state = {"messages": self._build_messages(query, history)}
        result = self.agent.invoke(input_state, context={"report": False})
        messages = result.get("messages", [])
        return AgentResult(
            answer=self._extract_final_answer(messages),
            reference_docs=self._extract_reference_docs(messages),
        )

    def execute(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """执行 Agent 并只返回回答文本。"""
        return self.execute_with_references(query, history).answer


_react_agent: ReactAgent | None = None


def get_react_agent() -> ReactAgent:
    """返回进程内复用的 Agent 实例。"""
    global _react_agent
    if _react_agent is None:
        _react_agent = ReactAgent()
    return _react_agent


if __name__ == "__main__":
    demo_agent = get_react_agent()
    question = "扫地机器人在潮湿环境中如何保养？"
    for piece in demo_agent.execute_stream(question):
        print(piece, end="", flush=True)
    print()
