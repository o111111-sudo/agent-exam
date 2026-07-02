import json

from app import memory


class FakePipeline:
    def __init__(self, client):
        self.client = client
        self.actions = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def rpush(self, key, value):
        self.actions.append(("rpush", key, value))
        return self

    def ltrim(self, key, start, end):
        self.actions.append(("ltrim", key, start, end))
        return self

    def expire(self, key, seconds):
        self.actions.append(("expire", key, seconds))
        return self

    def execute(self):
        self.client.actions.extend(self.actions)


class FakeRedis:
    def __init__(self):
        self.actions = []
        self.items = []

    def pipeline(self):
        return FakePipeline(self)

    def lrange(self, *_):
        return self.items

    def delete(self, key):
        self.actions.append(("delete", key))


def test_memory_round_trip(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(memory, "redis_client", fake)
    memory.save_short_message(7, "user", "你好")
    saved = next(action[2] for action in fake.actions if action[0] == "rpush")
    fake.items = [saved]
    assert memory.load_short_messages(7) == [{"role": "user", "content": "你好"}]
    assert json.loads(saved)["content"] == "你好"


def test_memory_key():
    assert memory.short_memory_key(12) == "conversation:12:recent_messages"
