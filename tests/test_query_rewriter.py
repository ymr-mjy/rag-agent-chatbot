from rag import query_rewriter


class _FakeChain:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload)
        if self.error:
            raise self.error
        return self.result


def test_standalone_question_does_not_call_rewrite(monkeypatch):
    chain = _FakeChain(result="不应被调用")
    monkeypatch.setattr(query_rewriter, "_get_rewrite_chain", lambda: chain)

    result = query_rewriter.build_retrieval_query(
        "小户型适合哪种扫地机器人？",
        [{"role": "user", "content": "你好"}],
    )

    assert result == "小户型适合哪种扫地机器人？"
    assert chain.calls == []


def test_follow_up_uses_rewritten_query(monkeypatch):
    chain = _FakeChain(result="扫拖一体机器人拖布多久清洗一次")
    monkeypatch.setattr(query_rewriter, "_get_rewrite_chain", lambda: chain)

    result = query_rewriter.build_retrieval_query(
        "那它多久清洗一次？",
        [
            {"role": "user", "content": "推荐一款小户型扫拖一体机器人"},
            {"role": "assistant", "content": "推荐带自动洗拖布基站的机型。"},
        ],
    )

    assert result == "扫拖一体机器人拖布多久清洗一次"
    assert chain.calls[0]["question"] == "那它多久清洗一次？"


def test_rewrite_failure_uses_deterministic_fallback(monkeypatch):
    chain = _FakeChain(error=RuntimeError("offline"))
    monkeypatch.setattr(query_rewriter, "_get_rewrite_chain", lambda: chain)

    result = query_rewriter.build_retrieval_query(
        "噪音大不大？",
        [{"role": "user", "content": "我家木地板，想买扫拖机器人"}],
    )

    assert result == "上一轮问题：我家木地板，想买扫拖机器人\n当前追问：噪音大不大？"
