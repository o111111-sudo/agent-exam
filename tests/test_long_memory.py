from app.long_memory import sanitize_memory_items


def test_allows_stable_user_preferences():
    result = sanitize_memory_items(
        [
            {"key": "preferred_name", "value": "张三"},
            {"key": "response_preference", "value": "希望回答简洁"},
        ]
    )
    assert result == {"preferred_name": "张三", "response_preference": "希望回答简洁"}


def test_blocks_sensitive_and_unknown_memory():
    result = sanitize_memory_items(
        [
            {"key": "preferred_name", "value": "我的身份证是123456789012345678"},
            {"key": "phone", "value": "13800138000"},
            {"key": "long_term_goal", "value": "学习 AI Agent"},
        ]
    )
    assert result == {"long_term_goal": "学习 AI Agent"}
