import json
import re

from sqlalchemy import select

from app.database import SessionLocal
from app.models import User


ALLOWED_MEMORY_KEYS = {
    "preferred_name",
    "occupation",
    "response_preference",
    "long_term_goal",
    "language",
    "expertise_level",
}
SENSITIVE_PATTERN = re.compile(
    r"身份证|银行卡|信用卡|密码|验证码|手机号|电话|邮箱|详细地址|住址|病历|"
    r"账号|账户|护照|社保卡|\b\d{11}\b|\b\d{15,18}[0-9Xx]?\b"
)


def _decode_profile(profile: str | None) -> dict[str, str]:
    if not profile:
        return {}
    try:
        value = json.loads(profile)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


def load_user_memory(user_id: int) -> dict[str, str]:
    with SessionLocal() as db:
        user = db.get(User, user_id)
        return _decode_profile(user.profile) if user else {}


def sanitize_memory_items(items: list) -> dict[str, str]:
    """白名单与敏感信息双重过滤，模型判断不能绕过此层。"""
    safe = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key", "")).strip()
        value = str(item.get("value", "")).strip()
        if key not in ALLOWED_MEMORY_KEYS or not value or len(value) > 200:
            continue
        if SENSITIVE_PATTERN.search(f"{key}:{value}"):
            continue
        safe[key] = value
    return safe


def save_user_memory(user_id: int, items: list) -> dict[str, str]:
    updates = sanitize_memory_items(items)
    with SessionLocal.begin() as db:
        user = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
        if user is None:
            user = User(id=user_id, name=f"用户{user_id}", profile="{}")
            db.add(user)
        profile = _decode_profile(user.profile)
        profile.update(updates)
        if "preferred_name" in profile:
            user.name = profile["preferred_name"]
        user.profile = json.dumps(profile, ensure_ascii=False)
    return profile


def format_long_memory(memory: dict[str, str]) -> str:
    return json.dumps(memory, ensure_ascii=False) if memory else "无"
