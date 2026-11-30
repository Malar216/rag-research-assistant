"""llm.py tests with a fake Ollama client (no server needed)."""

from types import SimpleNamespace

import pytest

from rpa import llm


class FakeClient:  # test double for the library object, not pipeline code
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(
            response=reply, eval_count=50, eval_duration=2e9, prompt_eval_count=100
        )


@pytest.fixture
def fake(monkeypatch):
    def install(replies):
        client = FakeClient(replies)
        monkeypatch.setattr(llm, "get_client", lambda host, timeout: client)
        monkeypatch.setattr(llm.time, "sleep", lambda s: None)
        return client

    return install


OPTS = {
    "num_ctx": 4096,
    "temperature": 0.1,
    "think": False,
    "seed": 7,
    "max_retries": 2,
    "retry_backoff_s": 0.0,
}


def test_generate_sets_num_ctx_and_think(fake):
    client = fake(["  hello  "])
    assert llm.generate("p", "m", **OPTS) == "hello"
    call = client.calls[0]
    assert call["options"]["num_ctx"] == 4096 and call["think"] is False
    assert call["options"]["seed"] == 7


def test_generate_retries_server_errors(fake):
    client = fake([ConnectionError("down"), ConnectionError("down"), "ok"])
    assert llm.generate("p", "m", **OPTS) == "ok" and len(client.calls) == 3


def test_generate_gives_up_after_max_retries(fake):
    fake([ConnectionError("down")] * 3)
    with pytest.raises(ConnectionError):
        llm.generate("p", "m", **OPTS)


def test_generate_json_parses_and_retries_bad_json_with_new_seed(fake):
    client = fake(["not json", '{"a": ""}', '{"a": "x"}'])
    out = llm.generate_json("p", "m", llm.string_schema("a"), **OPTS)
    assert out["a"] == "x" and out["_llm"]["tokens_per_s"] == 25.0
    assert [c["options"]["seed"] for c in client.calls] == [7, 8, 9]
    assert client.calls[0]["format"]["required"] == ["a"]


def test_llm_options_from_config(cfg):
    opts = llm.llm_options(cfg, "synthetic")
    assert opts["num_ctx"] == cfg["llm"]["num_ctx"]["synthetic"]
    assert opts["think"] is False and opts["seed"] == cfg["seed"]
