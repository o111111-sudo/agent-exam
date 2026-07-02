from langchain_core.documents import Document

from app.rag import (
    chinese_tokenize,
    expand_legal_query,
    reciprocal_rank_fusion,
    split_documents,
    split_law_by_article,
)


def test_split_law_by_article():
    docs = split_law_by_article(
        "第一条 本条正文。\n第二条 下一条正文。",
        "测试法",
        "test.md",
    )
    assert len(docs) == 2
    assert docs[0].metadata["article_no"] == "第一条"
    assert "本条正文" in docs[0].page_content


def test_split_documents_falls_back_for_notes():
    chunks = split_documents(
        [Document(page_content="普通法律学习笔记", metadata={"source": "note.md", "law_name": "笔记"})]
    )
    assert len(chunks) == 1
    assert chunks[0].metadata["chunk_index"] == 1


def test_article_reference_inside_body_does_not_create_chunk():
    docs = split_law_by_article(
        "第一条 本条依照本法第五百一十条处理。\n第二条 下一条正文。",
        "测试法",
        "test.md",
    )
    assert [doc.metadata["article_no"] for doc in docs] == ["第一条", "第二条"]


def test_debt_query_expansion():
    expanded = expand_legal_query("有人欠我钱怎么办")
    assert "民间借贷" in expanded
    assert "返还借款" in expanded


def test_chinese_bm25_tokenizer():
    tokens = chinese_tokenize("借款人到期不还钱")
    assert "借款人" in tokens
    assert "到期" in tokens


def test_rrf_fallback_merges_duplicate_documents():
    first = Document(page_content="第一条", metadata={"source": "a", "article_no": "第一条", "chunk_index": 1})
    second = Document(page_content="第二条", metadata={"source": "a", "article_no": "第二条", "chunk_index": 2})
    ranked = reciprocal_rank_fusion([[first, second], [first]], top_k=2)
    assert [item[0].page_content for item in ranked] == ["第一条", "第二条"]
