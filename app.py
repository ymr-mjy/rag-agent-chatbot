"""Streamlit 对话页面入口。"""

import streamlit as st

from agent.react_agent import get_react_agent


MAX_HISTORY_MESSAGES = 6


def get_recent_history(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """提取用户和助手消息，只保留最近三轮对话。"""
    history = [
        {"role": message["role"], "content": message["content"]}
        for message in messages
        if message["role"] in {"user", "assistant"} and message.get("content")
    ]
    return history[-MAX_HISTORY_MESSAGES:]


st.set_page_config(page_title="扫地机器人智能客服", page_icon="🤖")
st.title("智扫通机器人智能客服")
st.divider()

# 浏览器会话首次打开时创建 Agent 和消息列表。
if "agent" not in st.session_state:
    st.session_state["agent"] = get_react_agent()
if "messages" not in st.session_state:
    st.session_state["messages"] = []

with st.sidebar:
    st.subheader("会话控制")
    if st.button("🔴 清空对话"):
        st.session_state["messages"] = []
        st.rerun()
    st.caption("示例：先问“我家 65 平适合哪种扫地机”，再追问“那耗材多久换一次”。")

# 渲染当前会话中的历史消息。
for message in st.session_state["messages"]:
    st.chat_message(message["role"]).write(message["content"])

prompt = st.chat_input("请输入你的问题")
if prompt:
    history = get_recent_history(st.session_state["messages"])
    st.session_state["messages"].append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(
                st.session_state["agent"].execute_stream(prompt, history)
            )
            answer = (answer or "").strip()
        except Exception:
            st.error("服务暂时不可用，请检查模型密钥、网络和知识库后重试。")
        else:
            if answer:
                st.session_state["messages"].append(
                    {"role": "assistant", "content": answer}
                )
