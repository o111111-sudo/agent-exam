import re
from pathlib import Path

import httpx
import jieba
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings


CHROMA_DIR = "data/chroma_db"
COLLECTION_NAME = "legal_knowledge_docs"
ARTICLE_PATTERN = re.compile(
    r"(?m)^(第[一二三四五六七八九十百千万零〇0-9]+条"
    r"(?:之[一二三四五六七八九十百千万零〇0-9]+)?)"
)
TITLE_PATTERN = re.compile(r'^title:\s*["\']?(.*?)["\']?\s*$', re.MULTILINE)
_ALL_CHUNKS_CACHE = None
_BM25_CACHE = {}


def get_embeddings():
    """创建用于法律文档向量化的 Embedding 模型。"""
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        check_embedding_ctx_length=False,
        chunk_size=10,
    )


def _law_name_from_markdown(text: str, path: Path) -> str:
    """优先读取 Markdown 元数据中的法律名称。"""
    match = TITLE_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    return path.stem


def load_markdown_docs(folder: str = "docs"):
    """递归加载 docs 目录中的 Markdown 文档。"""
    documents = []
    for path in sorted(Path(folder).rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": path.as_posix(),
                    "law_name": _law_name_from_markdown(text, path),
                },
            )
        )
    return documents


def split_law_by_article(text: str, law_name: str, source: str):
    """按“第×条”切分法律文本，并保存可溯源元数据。"""
    parts = ARTICLE_PATTERN.split(text)
    docs = []
    for index in range(1, len(parts), 2):
        article_no = parts[index]
        article_body = parts[index + 1].strip() if index + 1 < len(parts) else ""
        if not article_body:
            continue
        docs.append(
            Document(
                page_content=f"{law_name}{article_no}\n{article_body}",
                metadata={
                    "law_name": law_name,
                    "article_no": article_no,
                    "source": source,
                    "doc_type": "law_article",
                },
            )
        )
    return docs


def split_documents(documents):
    """法律按条切分；没有条文结构的资料按固定长度切分。"""
    chunks = []
    fallback_documents = []

    for document in documents:
        article_docs = split_law_by_article(
            document.page_content,
            document.metadata.get("law_name", "未知法律"),
            document.metadata.get("source", "unknown"),
        )
        if article_docs:
            chunks.extend(article_docs)
        else:
            fallback_documents.append(document)

    if fallback_documents:
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
        chunks.extend(splitter.split_documents(fallback_documents))

    for chunk_index, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_index"] = chunk_index
    return chunks


def get_vector_store():
    """连接本地 Chroma 法律知识库。"""
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=get_embeddings(),
    )


def rebuild_vector_store(folder: str = "docs"):
    """重新读取法律资料并覆盖构建 Chroma 向量索引。"""
    documents = load_markdown_docs(folder)
    chunks = split_documents(documents)
    if not chunks:
        raise ValueError(f"目录 {folder!r} 中没有可索引的 Markdown 内容")

    vector_store = get_vector_store()
    try:
        vector_store.delete_collection()
    except Exception:
        pass

    vector_store = get_vector_store()
    vector_store.add_documents(chunks)
    return {"documents": len(documents), "chunks": len(chunks)}


def retrieve_docs(question: str, top_k: int = 4, law_names: list[str] | None = None):
    """执行基础向量检索，返回接口可直接使用的字典。"""
    vector_store = get_vector_store()
    search_kwargs = {"k": top_k}
    if law_names:
        search_kwargs["filter"] = {"law_name": {"$in": law_names}}
    docs_with_scores = vector_store.similarity_search_with_relevance_scores(question, **search_kwargs)
    if law_names and not docs_with_scores:
        docs_with_scores = vector_store.similarity_search_with_relevance_scores(question, k=top_k)
    return [
        {
            "source_id": f"来源{index}",
            "source": doc.metadata.get("source", "unknown"),
            "law_name": doc.metadata.get("law_name", "未知法律"),
            "article_no": doc.metadata.get("article_no", "未知条号"),
            "chunk_index": doc.metadata.get("chunk_index"),
            "relevance_score": round(score, 4),
            "content": doc.page_content,
        }
        for index, (doc, score) in enumerate(docs_with_scores, start=1)
    ]


def expand_legal_query(question: str) -> str:
    """把常见口语纠纷表达补充为法律语义，提升向量召回。"""
    expansions = []
    if any(word in question for word in ("欠钱", "欠我", "借钱", "借款", "借给", "还钱", "要债")):
        expansions.append("民间借贷 借款合同 返还借款 到期还款")
    if any(word in question for word in ("拖欠工资", "不发工资", "辞退", "开除")):
        expansions.append("劳动合同 工资报酬 解除劳动合同 经济补偿")
    if any(word in question for word in ("房东", "押金", "退租", "租房")):
        expansions.append("房屋租赁 租赁合同 押金 返还租赁物")
    return " ".join([question, *expansions])


def chinese_tokenize(text: str) -> list[str]:
    """为 BM25 提供中文词语和单字混合分词。"""
    words = [word.strip() for word in jieba.lcut(text) if word.strip()]
    chars = [char for char in text if "\u4e00" <= char <= "\u9fff"]
    return words + chars


def build_keyword_retriever(all_chunks):
    """使用中文分词后的法律 chunks 构建 BM25 检索器。"""
    retriever = BM25Retriever.from_documents(
        all_chunks,
        preprocess_func=chinese_tokenize,
    )
    retriever.k = 15
    return retriever


def get_keyword_retriever(law_names: list[str] | None = None):
    """按目标法律缓存 BM25 索引。"""
    global _ALL_CHUNKS_CACHE
    key = tuple(sorted(law_names or []))
    if key in _BM25_CACHE:
        return _BM25_CACHE[key]
    if _ALL_CHUNKS_CACHE is None:
        _ALL_CHUNKS_CACHE = split_documents(load_markdown_docs("docs"))
    chunks = _ALL_CHUNKS_CACHE
    if law_names:
        allowed = set(law_names)
        chunks = [doc for doc in chunks if doc.metadata.get("law_name") in allowed]
    if not chunks:
        chunks = _ALL_CHUNKS_CACHE
    _BM25_CACHE[key] = build_keyword_retriever(chunks)
    return _BM25_CACHE[key]


def keyword_retrieve(question: str, keyword_retriever, top_k: int = 10):
    docs = keyword_retriever.invoke(question)
    return docs[:top_k]


def vector_retrieve(
    question: str, top_k: int = 15, law_names: list[str] | None = None
):
    vector_store = get_vector_store()
    kwargs = {"k": top_k}
    if law_names:
        kwargs["filter"] = {"law_name": {"$in": law_names}}
    docs = vector_store.similarity_search(question, **kwargs)
    if law_names and not docs:
        docs = vector_store.similarity_search(question, k=top_k)
    return docs


def merge_by_source_and_article(docs):
    """按照来源和条号合并关键词、向量检索的重复结果。"""
    seen = set()
    merged = []
    for doc in docs:
        key = (
            doc.metadata.get("source"),
            doc.metadata.get("article_no"),
            doc.metadata.get("chunk_index"),
        )
        if key not in seen:
            seen.add(key)
            merged.append(doc)
    return merged


def simple_rerank_score(question: str, content: str) -> int:
    """HTML 示例中的轻量中文字符命中重排。"""
    ignore_chars = set("，。！？、；： 的了我你他她它")
    tokens = [char for char in question if char not in ignore_chars]
    return sum(content.count(char) for char in tokens)


def rerank(question: str, docs, top_k: int = 5):
    scored_docs = [
        (simple_rerank_score(question, doc.page_content), doc) for doc in docs
    ]
    scored_docs.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored_docs[:top_k]]


def _doc_key(doc: Document) -> tuple:
    return (
        doc.metadata.get("source"),
        doc.metadata.get("article_no"),
        doc.metadata.get("chunk_index"),
    )


def reciprocal_rank_fusion(rankings: list[list[Document]], top_k: int = 5):
    """专业 reranker 不可用时，用 RRF 融合双路排名。"""
    scores = {}
    documents = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            key = _doc_key(doc)
            documents[key] = doc
            scores[key] = scores.get(key, 0.0) + 1 / (60 + rank)
    ordered = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [(documents[key], scores[key]) for key in ordered]


def professional_rerank(question: str, docs: list[Document], top_k: int = 5):
    """调用百炼 qwen3-rerank 对双路召回候选进行语义精排。"""
    if not docs:
        return []
    if not settings.rerank_api_key:
        raise RuntimeError("未配置 RERANK_API_KEY")
    response = httpx.post(
        settings.rerank_base_url.rstrip("/") + "/reranks",
        headers={
            "Authorization": f"Bearer {settings.rerank_api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": settings.rerank_model,
            "query": question,
            "documents": [doc.page_content for doc in docs],
            "top_n": min(top_k, len(docs)),
            "instruct": "Given a legal question, retrieve passages that directly support an accurate answer.",
        },
        timeout=30,
    )
    response.raise_for_status()
    results = response.json().get("results", [])
    reranked = []
    for item in results:
        index = item.get("index")
        if isinstance(index, int) and 0 <= index < len(docs):
            reranked.append((docs[index], float(item.get("relevance_score", 0))))
    if not reranked:
        raise RuntimeError("reranker 未返回有效结果")
    return reranked


def hybrid_retrieve_docs(
    question: str,
    top_k: int = 5,
    law_names: list[str] | None = None,
):
    """向量15条 + 中文BM25 15条 + 去重 + qwen3-rerank 精排。"""
    vector_docs = vector_retrieve(question, top_k=15, law_names=law_names)
    keyword_retriever = get_keyword_retriever(law_names)
    keyword_docs = keyword_retrieve(question, keyword_retriever, top_k=15)
    candidates = merge_by_source_and_article(vector_docs + keyword_docs)

    method = "qwen3-rerank"
    try:
        ranked = professional_rerank(question, candidates, top_k=top_k)
    except (httpx.HTTPError, RuntimeError, ValueError):
        method = "rrf-fallback"
        ranked = reciprocal_rank_fusion([vector_docs, keyword_docs], top_k=top_k)

    return [
        {
            "source_id": f"来源{index}",
            "source": doc.metadata.get("source", "unknown"),
            "law_name": doc.metadata.get("law_name", "未知法律"),
            "article_no": doc.metadata.get("article_no", "未知条号"),
            "chunk_index": doc.metadata.get("chunk_index"),
            "relevance_score": round(score, 4),
            "retrieval_method": method,
            "content": doc.page_content,
        }
        for index, (doc, score) in enumerate(ranked, start=1)
    ]


def hybrid_retrieve(question: str, keyword_retriever=None, top_k: int = 5):
    """兼容旧调用方，返回 Document 列表。"""
    results = hybrid_retrieve_docs(question, top_k=top_k)
    return [
        Document(page_content=item["content"], metadata={key: value for key, value in item.items() if key != "content"})
        for item in results
    ]


def format_sources_for_prompt(docs):
    """将检索结果转换成带引用编号的 Prompt 上下文。"""
    blocks = []
    sources = []
    for index, doc in enumerate(docs, start=1):
        law_name = doc.metadata.get("law_name", "未知法律")
        article_no = doc.metadata.get("article_no", "未知条号")
        source = doc.metadata.get("source", "unknown")
        blocks.append(f"[{index}] {law_name}{article_no}\n{doc.page_content}")
        sources.append(
            {
                "id": index,
                "law_name": law_name,
                "article_no": article_no,
                "source": source,
            }
        )
    return "\n\n".join(blocks), sources
