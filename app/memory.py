import json

import redis

from app.config import settings


redis_client = redis.Redis(
    host=settings.redis_host,
    port=settings.redis_port,
    db=settings.redis_db,
    decode_responses=True,
    socket_connect_timeout=2,
    socket_timeout=2,
)


def short_memory_key(conversation_id: int) -> str:
    return f"conversation:{conversation_id}:recent_messages"


def save_short_message(
    conversation_id: int, role: str, content: str, max_len: int = 10
) -> None:
    key = short_memory_key(conversation_id)
    message = json.dumps({"role": role, "content": content}, ensure_ascii=False)
    with redis_client.pipeline() as pipe:
        pipe.rpush(key, message)
        pipe.ltrim(key, -max_len, -1)
        pipe.expire(key, 60 * 60 * 24)
        pipe.execute()


def load_short_messages(conversation_id: int) -> list[dict[str, str]]:
    key = short_memory_key(conversation_id)
    return [json.loads(item) for item in redis_client.lrange(key, 0, -1)]


def clear_short_messages(conversation_id: int) -> None:
    redis_client.delete(short_memory_key(conversation_id))
