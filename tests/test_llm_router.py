from app import llm


def test_fallback_plan_for_debt_question():
    plan = llm._fallback_retrieval_plan("有人欠我钱怎么办")
    assert plan["query_type"] == "legal"
    assert plan["category"] == "借贷纠纷"
    assert "中华人民共和国民法典" in plan["target_laws"]
    assert "民间借贷" in plan["rewritten_query"]


def test_fallback_plan_for_general_chat():
    plan = llm._fallback_retrieval_plan("帮我写一首春天的诗")
    assert plan["query_type"] == "general"
    assert plan["need_rag"] is False


def test_canonical_laws_reject_unknown_names():
    result = llm._canonical_laws(["民法典", "不存在的法律"])
    assert result == ["中华人民共和国民法典"]
