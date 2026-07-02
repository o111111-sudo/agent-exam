from app import graph


def base_state(question: str):
    return {
        "user_input": question,
        "query_type": "",
        "retrieval_plan": {},
        "long_memory": "",
        "recent_messages": [],
        "retrieved_docs": [],
        "tool_result": "",
        "draft_answer": "",
        "final_answer": "",
    }


def test_analyze_routes_legal(monkeypatch):
    monkeypatch.setattr(graph, "build_retrieval_plan", lambda _: {"query_type": "legal"})
    state = graph.analyze_node(base_state("拖欠工资怎么办"))
    assert graph.route_after_analyze(state) == "legal"


def test_analyze_routes_general(monkeypatch):
    monkeypatch.setattr(graph, "build_retrieval_plan", lambda _: {"query_type": "general"})
    state = graph.analyze_node(base_state("你好"))
    assert graph.route_after_analyze(state) == "general"


def test_general_answer_skips_legal_context(monkeypatch):
    monkeypatch.setattr(graph, "call_llm", lambda messages: "普通回答")
    state = base_state("讲个笑话")
    state["query_type"] = "general"
    state = graph.general_answer_node(state)
    state = graph.review_node(state)
    assert state["final_answer"] == "普通回答"
    assert state["retrieved_docs"] == []


def test_normalize_mcp_content_blocks():
    result = [
        {
            "type": "text",
            "text": '{"category": "合同纠纷", "question": "有人欠我钱怎么办"}',
        }
    ]
    assert graph.normalize_mcp_result(result)["category"] == "合同纠纷"


def test_retrieval_plan_can_skip_mcp():
    state = base_state("民法典第一条是什么")
    state["retrieval_plan"] = {"need_mcp": False}
    assert graph.route_after_retrieve(state) == "answer"
