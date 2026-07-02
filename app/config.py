import os
from urllib.parse import quote_plus

from dotenv import load_dotenv


load_dotenv()


def _clean(value: str | None, default: str = "") -> str:
    return (value or default).strip().strip('"“”')


class Settings:
    def __init__(self):
        self.app_name = _clean(os.getenv("APP_NAME"), "AI Legal MCP Assistant")

        mysql_host = _clean(os.getenv("MYSQL_HOST") or os.getenv("MYDQL_HOST"), "127.0.0.1")
        mysql_port = int(_clean(os.getenv("MYSQL_PORT"), "3306"))
        mysql_database = _clean(os.getenv("MYSQL_DATABASE"), "legal_assistant")
        mysql_user = quote_plus(_clean(os.getenv("MYSQL_USER"), "root"))
        mysql_password = quote_plus(_clean(os.getenv("MYSQL_PASSWORD")))
        self.mysql_url = (
            f"mysql+pymysql://{mysql_user}:{mysql_password}"
            f"@{mysql_host}:{mysql_port}/{mysql_database}?charset=utf8mb4"
        )

        self.redis_host = _clean(os.getenv("REDIS_HOST"), "127.0.0.1")
        self.redis_port = int(_clean(os.getenv("REDIS_PORT"), "6379"))
        self.redis_db = int(_clean(os.getenv("REDIS_DB"), "0"))

        self.ai_base_url = _clean(os.getenv("AI_BASE_URL")) or None
        self.ai_api_key = _clean(os.getenv("AI_API_KEY")) or None
        self.ai_model = _clean(os.getenv("AI_MODEL")) or None
        self.embedding_base_url = _clean(os.getenv("EMBEDDING_BASE_URL")) or None
        self.embedding_api_key = _clean(os.getenv("EMBEDDING_API_KEY")) or None
        self.embedding_model = _clean(os.getenv("EMBEDDING_MODEL")) or None
        self.rerank_base_url = _clean(
            os.getenv("RERANK_BASE_URL"),
            "https://dashscope.aliyuncs.com/compatible-api/v1",
        )
        self.rerank_api_key = _clean(
            os.getenv("RERANK_API_KEY") or os.getenv("EMBEDDING_API_KEY")
        ) or None
        self.rerank_model = _clean(os.getenv("RERANK_MODEL"), "qwen3-rerank")


settings = Settings()
