from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from redis import RedisError

from app.config import settings
from app.graph import agent_graph
from app.llm import analyze_long_term_memory
from app.long_memory import format_long_memory, load_user_memory, save_user_memory
from app.memory import load_short_messages, save_short_message
from app.rag import rebuild_vector_store


app = FastAPI(title=settings.app_name)
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


class ChatRequest(BaseModel):
    user_id: int = Field(gt=0)
    conversation_id: int = Field(gt=0)
    message: str = Field(min_length=1, max_length=4000)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/rag/rebuild")
def rebuild_rag():
    try:
        result = rebuild_vector_store(folder="docs")
        return {"message": "RAG 知识库重建完成", "result": result}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"RAG 重建失败：{exc}") from exc


@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        recent_messages = load_short_messages(request.conversation_id)
        save_short_message(request.conversation_id, "user", request.message)
    except RedisError as exc:
        raise HTTPException(status_code=503, detail="Redis 暂不可用，请确认服务已启动") from exc

    try:
        long_memory = load_user_memory(request.user_id)
        memory_decision = analyze_long_term_memory(request.message, long_memory)
        if memory_decision["should_save"]:
            long_memory = save_user_memory(
                request.user_id,
                memory_decision["memories"],
            )
    except Exception:
        long_memory = {}

    try:
        result = await agent_graph.ainvoke(
            {
                "user_input": request.message,
                "query_type": "",
                "retrieval_plan": {},
                "long_memory": format_long_memory(long_memory),
                "recent_messages": recent_messages,
                "retrieved_docs": [],
                "tool_result": "",
                "draft_answer": "",
                "final_answer": "",
            }
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent 执行失败：{exc}") from exc

    answer = result["final_answer"]
    try:
        save_short_message(request.conversation_id, "assistant", answer)
    except RedisError:
        pass

    return {
        "answer": answer,
        "sources": [
            {
                "source_id": item["source_id"],
                "source": item["source"],
                "law_name": item.get("law_name"),
                "article_no": item.get("article_no"),
                "chunk_index": item["chunk_index"],
                "relevance_score": item["relevance_score"],
            }
            for item in result["retrieved_docs"]
        ],
        "tool_result": result["tool_result"],
    }
