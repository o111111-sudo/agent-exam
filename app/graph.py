import json
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from app.context import build_context
from app.llm import build_retrieval_plan, call_llm
from app.mcp_client import load_mcp_tools
from app.prompts import SYSTEM_PROMPT
from app.rag import hybrid_retrieve_docs


class AgentState(TypedDict):
    user_input: str
    query_type: str
    retrieval_plan: dict
    long_memory: str
    recent_messages: list
    retrieved_docs: list[dict]
    tool_result: str
    draft_answer: str
    final_answer: str


def analyze_node(state: AgentState):
    state["retrieval_plan"] = build_retrieval_plan(state["user_input"])
    state["query_type"] = state["retrieval_plan"]["query_type"]
    return state


def route_after_analyze(state: AgentState) -> Literal["legal", "general"]:
    return "legal" if state["query_type"] == "legal" else "general"


def normalize_mcp_result(result: Any) -> Any:
    """将 MCP adapter 的内容块列表还原为工具原始 JSON。"""
    if isinstance(result, dict):
        return result
    if isinstance(result, list):
        for item in result:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                try:
                    return json.loads(item["text"])
                except json.JSONDecodeError:
                    continue
    if isinstance(result, str):
        try:
            return json.loads(result)
        except json.JSONDecodeError:
            return result
    return result


def retrieve_node(state: AgentState):
    try:
        plan = state["retrieval_plan"]
        if not plan.get("need_rag", True):
            state["retrieved_docs"] = []
            return state
        state["retrieved_docs"] = hybrid_retrieve_docs(
            plan.get("rewritten_query") or state["user_input"],
            top_k=5,
            law_names=plan.get("target_laws") or None,
        )
    except Exception as exc:
        state["retrieved_docs"] = []
        state["tool_result"] = f"RAG 暂不可用：{type(exc).__name__}"
    return state


def route_after_retrieve(state: AgentState) -> Literal["tool", "answer"]:
    return "tool" if state["retrieval_plan"].get("need_mcp", True) else "answer"


async def tool_node(state: AgentState):
    try:
        tools = await load_mcp_tools()
        plan = state["retrieval_plan"]
        classification = {
            "category": plan.get("category", "一般法律咨询"),
            "source": "LLM检索计划",
        }
        risk_checklist = {}
        category = classification["category"]
        for tool in tools:
            if tool.name == "generate_legal_risk_checklist":
                risk_checklist = normalize_mcp_result(
                    await tool.ainvoke({"category": category})
                )
                break
        state["tool_result"] = str(
            {"classification": classification, "risk_checklist": risk_checklist}
        )
    except Exception as exc:
        previous = state.get("tool_result", "")
        state["tool_result"] = (previous + "；" if previous else "") + f"MCP 暂不可用：{type(exc).__name__}"
    return state


def answer_node(state: AgentState):
    messages = build_context(
        system_prompt=SYSTEM_PROMPT,
        long_memory=state["long_memory"],
        recent_messages=state["recent_messages"],
        retrieved_docs=state["retrieved_docs"],
        tool_result=state["tool_result"],
        user_input=state["user_input"],
    )
    state["draft_answer"] = call_llm(messages)
    return state


def general_answer_node(state: AgentState):
    messages = [
        {
            "role": "system",
            "content": "你是一个友好、准确的 AI 助手。自然回答用户的普通问题；不需要强行联系法律。",
        },
        *(state["recent_messages"] or []),
        {"role": "user", "content": state["user_input"]},
    ]
    state["retrieved_docs"] = []
    state["tool_result"] = ""
    state["draft_answer"] = call_llm(messages)
    return state


def review_node(state: AgentState):
    answer = state["draft_answer"] or "暂时没有生成有效回答，请检查模型、知识库和 MCP 配置。"
    if state["query_type"] == "legal":
        disclaimer = "以下内容仅供法律信息参考，不构成正式法律意见。"
        state["final_answer"] = f"{disclaimer}\n\n{answer}"
    else:
        state["final_answer"] = answer
    return state


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("analyze", analyze_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("tool", tool_node)
    graph.add_node("answer", answer_node)
    graph.add_node("general_answer", general_answer_node)
    graph.add_node("review", review_node)
    graph.set_entry_point("analyze")
    graph.add_conditional_edges(
        "analyze",
        route_after_analyze,
        {"legal": "retrieve", "general": "general_answer"},
    )
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"tool": "tool", "answer": "answer"},
    )
    graph.add_edge("tool", "answer")
    graph.add_edge("answer", "review")
    graph.add_edge("general_answer", "review")
    graph.add_edge("review", END)
    return graph.compile()


agent_graph = build_graph()
