import json


MAX_CONTEXT_CHARS = 6000


def build_context(
    system_prompt,
    long_memory,
    recent_messages,
    retrieved_docs,
    tool_result,
    user_input,
):
    context_parts = [
        {"role": "system", "content": system_prompt},
        {"role": "system", "content": f"用户长期记忆：{long_memory or '无'}"},
        {
            "role": "system",
            "content": "RAG 检索资料（引用格式为[来源1]）：\n"
            + json.dumps(retrieved_docs, ensure_ascii=False),
        },
        {
            "role": "system",
            "content": (
                "MCP 辅助结果（仅用于分类和风险提醒，不属于可引用法律来源，"
                "禁止标注为[来源N]）："
                f"{tool_result or '无'}"
            ),
        },
    ]
    context_parts.extend(recent_messages or [])
    context_parts.append({"role": "user", "content": user_input})

    if sum(len(str(item.get("content", ""))) for item in context_parts) > MAX_CONTEXT_CHARS:
        context_parts = context_parts[:4] + context_parts[-6:]
    return context_parts
