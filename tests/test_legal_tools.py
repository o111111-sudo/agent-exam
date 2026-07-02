from mcp_servers.legal_tools_server import classify_legal_question


def test_debt_question_is_contract_dispute():
    result = classify_legal_question("有人欠我钱怎么办")
    assert result["category"] == "合同纠纷"
