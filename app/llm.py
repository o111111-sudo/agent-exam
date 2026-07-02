import json
import re

from langchain_openai import ChatOpenAI

from app.config import settings


def _chat_model(temperature: float = 0.2):
    return ChatOpenAI(
        model=settings.ai_model,
        api_key=settings.ai_api_key,
        base_url=settings.ai_base_url,
        temperature=temperature,
    )


def call_llm(messages: list[dict]) -> str:
    if not all((settings.ai_base_url, settings.ai_api_key, settings.ai_model)):
        return "请先在 .env 中配置 AI_BASE_URL、AI_API_KEY 和 AI_MODEL。"

    response = _chat_model().invoke(messages)
    content = response.content
    return content if isinstance(content, str) else str(content)


LAW_NAMES = (
    "中华人民共和国民法典",
    "中华人民共和国刑法",
    "中华人民共和国民事诉讼法",
    "中华人民共和国劳动合同法",
    "中华人民共和国个人信息保护法",
    "中华人民共和国公司法",
)


def _fallback_retrieval_plan(question: str) -> dict:
    """模型不可用或输出异常时的确定性兜底计划。"""
    rules = (
        (("工资", "离职", "辞退", "劳动", "开除"), "劳动纠纷", (LAW_NAMES[3],), "劳动合同 工资报酬 经济补偿"),
        (("欠钱", "欠我", "借钱", "借款", "借给", "还钱", "要债", "债务", "债权"), "借贷纠纷", (LAW_NAMES[0], LAW_NAMES[2]), "民间借贷 借款合同 返还借款 到期还款"),
        (("合同", "违约", "定金"), "合同纠纷", (LAW_NAMES[0],), "合同履行 违约责任 损害赔偿"),
        (("公司", "股东", "股权", "董事"), "公司纠纷", (LAW_NAMES[5],), "公司治理 股东权利 公司责任"),
        (("个人信息", "隐私", "数据泄露"), "个人信息", (LAW_NAMES[4],), "个人信息处理 权益保护"),
        (("犯罪", "刑法", "判刑", "拘役"), "刑事问题", (LAW_NAMES[1],), "犯罪构成 刑事责任 刑罚"),
        (("起诉", "法院", "执行", "管辖", "诉讼"), "民事程序", (LAW_NAMES[2],), "民事诉讼 管辖 执行 程序"),
        (("租房", "房东", "押金", "离婚", "继承", "赔偿", "权利", "责任", "法律", "违法"), "民事纠纷", (LAW_NAMES[0],), "民事权利 责任 救济"),
    )
    for words, category, laws, expansion in rules:
        if any(word in question for word in words):
            return {
                "query_type": "legal",
                "category": category,
                "rewritten_query": f"{question} {expansion}",
                "target_laws": list(laws),
                "need_rag": True,
                "need_mcp": True,
                "route_source": "fallback",
            }
    return {
        "query_type": "general",
        "category": "普通聊天",
        "rewritten_query": question,
        "target_laws": [],
        "need_rag": False,
        "need_mcp": False,
        "route_source": "fallback",
    }


def _canonical_laws(values) -> list[str]:
    if not isinstance(values, list):
        return []
    matched = []
    for value in values:
        text = str(value)
        for law_name in LAW_NAMES:
            short_name = law_name.removeprefix("中华人民共和国")
            if law_name in text or short_name in text:
                if law_name not in matched:
                    matched.append(law_name)
    return matched


def build_retrieval_plan(question: str) -> dict:
    """让大模型把自然语言转换为可执行、受约束的检索计划。"""
    fallback = _fallback_retrieval_plan(question)
    if not all((settings.ai_base_url, settings.ai_api_key, settings.ai_model)):
        return fallback

    response = _chat_model(temperature=0).invoke(
        [
            {
                "role": "system",
                "content": (
                    "你是中国法律助手的检索规划器。把用户问题转换为 JSON，禁止输出解释或 Markdown。"
                    "字段必须是：query_type(legal或general)、category、rewritten_query、"
                    "target_laws(数组)、need_rag(布尔)、need_mcp(布尔)。"
                    "普通聊天、编程、天气、写作等设为general且不使用RAG/MCP。"
                    "法律知识、权利义务、纠纷、合同、诉讼、犯罪、合规问题设为legal。"
                    "rewritten_query要将口语改写为适合检索法条的法律表达，但保留原始事实。"
                    "target_laws只能从以下名称选择，可为空："
                    + "、".join(LAW_NAMES)
                    + "。涉及具体纠纷处理、风险或程序时need_mcp为true；纯法条知识可为false。"
                ),
            },
            {"role": "user", "content": question},
        ]
    )
    raw = str(response.content).strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return fallback
    try:
        parsed = json.loads(match.group())
    except (json.JSONDecodeError, TypeError):
        return fallback

    query_type = "legal" if parsed.get("query_type") == "legal" else "general"
    if query_type == "general":
        return {
            "query_type": "general",
            "category": str(parsed.get("category") or "普通聊天"),
            "rewritten_query": question,
            "target_laws": [],
            "need_rag": False,
            "need_mcp": False,
            "route_source": "llm",
        }
    rewritten_query = str(parsed.get("rewritten_query") or fallback["rewritten_query"])
    if fallback["query_type"] == "legal" and fallback["rewritten_query"] != question:
        rewritten_query = f"{rewritten_query} {fallback['rewritten_query']}"
    return {
        "query_type": "legal",
        "category": str(parsed.get("category") or fallback["category"]),
        "rewritten_query": rewritten_query,
        "target_laws": _canonical_laws(parsed.get("target_laws")) or fallback["target_laws"],
        "need_rag": True,
        "need_mcp": bool(parsed.get("need_mcp", True)),
        "route_source": "llm",
    }


def classify_intent(question: str) -> str:
    """兼容旧调用方；新流程使用完整检索计划。"""
    return build_retrieval_plan(question)["query_type"]


def analyze_long_term_memory(message: str, current_memory: dict) -> dict:
    """让模型判断用户消息中是否包含值得跨会话保存的稳定信息。"""
    if not all((settings.ai_base_url, settings.ai_api_key, settings.ai_model)):
        return {"should_save": False, "memories": [], "reason": "model_unavailable"}
    response = _chat_model(temperature=0).invoke(
        [
            {
                "role": "system",
                "content": (
                    "你是长期记忆筛选器。只输出JSON，格式为："
                    '{"should_save":true或false,"memories":[{"key":"字段","value":"内容"}],"reason":"简短原因"}。'
                    "仅保存未来多个对话仍有帮助的稳定信息，允许字段只有：preferred_name、occupation、"
                    "response_preference、long_term_goal、language、expertise_level。"
                    "不要保存一次性问题、当前情绪、临时任务、法律案件事实、聊天原文。"
                    "严禁保存身份证、银行卡、密码、验证码、联系方式、精确地址、健康病历、财务账户等敏感信息。"
                    "用户明确要求记住时也必须遵守敏感信息限制。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"已有记忆：{json.dumps(current_memory, ensure_ascii=False)}\n"
                    f"本轮消息：{message}"
                ),
            },
        ]
    )
    raw = str(response.content).strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"should_save": False, "memories": [], "reason": "invalid_output"}
    try:
        result = json.loads(match.group())
    except (json.JSONDecodeError, TypeError):
        return {"should_save": False, "memories": [], "reason": "invalid_json"}
    return {
        "should_save": bool(result.get("should_save")),
        "memories": result.get("memories") if isinstance(result.get("memories"), list) else [],
        "reason": str(result.get("reason", "")),
    }
