"""Цикл агента на подставном клиенте: подтверждение действий, ошибки инструментов, лимит шагов."""

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest

from scoring import agent as agent_module
from scoring.agent import DECLINED, MAX_TOOL_ITERATIONS, REPEATED, Agent, image_block
from scoring.config import Settings
from scoring.ops import TOOLS, OpsError

SETTINGS = Settings(otel_sdk_disabled=True)


def tool_use(name, tool_input=None, call_id="t1"):
    function = SimpleNamespace(name=name, arguments=json.dumps(tool_input or {}))
    return SimpleNamespace(id=call_id, type="function", function=function)


class Message(SimpleNamespace):
    def model_dump(self, exclude_none=False):
        calls = [
            {"id": c.id, "type": c.type, "function": vars(c.function)}
            for c in self.tool_calls or []
        ]
        return {"role": "assistant", "content": self.content, "tool_calls": calls}


def reply(*calls, content=None, finish_reason="tool_calls"):
    message = Message(content=content, tool_calls=list(calls) or None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        model="bonsai2-27b",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def done(text="Готово"):
    return reply(content=text, finish_reason="stop")


class FakeClient:
    """Отдаёт заготовленные ответы по порядку, последний повторяет."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        # История мутирует после вызова, а проверять нужно то, что ушло в запрос
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


class FakeOps:
    def __init__(self, error=None):
        self.calls = []
        self.error = error

    def call(self, name, args):
        self.calls.append((name, args))
        if self.error:
            raise self.error
        return "ok"


def last_results(client):
    """Сообщения role=tool, которыми кончается последний запрос к модели."""
    messages = client.requests[-1]["messages"]
    tail = []
    while messages and messages[-1]["role"] == "tool":
        tail.insert(0, messages.pop())
    return tail


def make_agent(client, tools, confirm):
    return Agent(client, tools, SETTINGS, confirm)


def test_declined_action_is_not_executed():
    client = FakeClient(reply(tool_use("scale_workers", {"count": 2})), done())
    tools = FakeOps()
    make_agent(client, tools, lambda name, args: False).send("добавь воркер")
    assert tools.calls == []
    [result] = last_results(client)
    assert result["content"] == DECLINED
    assert result["tool_call_id"] == "t1"


def test_confirmed_action_runs_once():
    client = FakeClient(reply(tool_use("purge_dlq")), done())
    tools, asked = FakeOps(), []
    make_agent(client, tools, lambda name, args: asked.append(name) or True).send("очисти DLQ")
    assert asked == ["purge_dlq"]
    assert tools.calls == [("purge_dlq", {})]


def test_read_tools_skip_confirmation_and_share_one_message():
    client = FakeClient(
        reply(tool_use("queue_status", call_id="a"), tool_use("list_alerts", call_id="b")),
        done(),
    )
    tools = FakeOps()

    def confirm(name, args):
        raise AssertionError("чтение не подтверждают")

    make_agent(client, tools, confirm).send("что с очередью?")
    assert [name for name, _ in tools.calls] == ["queue_status", "list_alerts"]
    assert [r["tool_call_id"] for r in last_results(client)] == ["a", "b"]


def test_tool_error_becomes_error_result():
    client = FakeClient(reply(tool_use("queue_status")), done())
    make_agent(client, FakeOps(error=OpsError("rabbitmq недоступен")), None).send("очередь?")
    [result] = last_results(client)
    assert result["content"].startswith("ОШИБКА")
    assert "rabbitmq недоступен" in result["content"]


def test_bad_arguments_reported_without_running():
    call = tool_use("scale_workers")
    call.function.arguments = "{count: 2"
    client = FakeClient(reply(call), done())
    tools = FakeOps()
    make_agent(client, tools, lambda name, args: True).send("добавь воркер")
    assert tools.calls == []
    [result] = last_results(client)
    assert "не JSON" in result["content"]


def test_request_parameters():
    client = FakeClient(done())
    make_agent(client, FakeOps(), None).send("привет")
    [request] = client.requests
    assert request["model"] == SETTINGS.llm_model
    assert request["extra_body"] is None
    assert request["messages"][0]["content"].startswith(agent_module.SYSTEM_PROMPT)


def test_thinking_switch():
    client = FakeClient(done())
    settings = Settings(otel_sdk_disabled=True, llm_thinking=True)
    Agent(client, FakeOps(), settings, None).send("привет")
    assert client.requests[0]["extra_body"] == agent_module.THINKING


def test_repeated_call_not_executed_again():
    client = FakeClient(reply(tool_use("queue_status")), reply(tool_use("queue_status")), done())
    tools = FakeOps()
    make_agent(client, tools, None).send("очередь?")
    assert tools.calls == [("queue_status", {})]
    [result] = last_results(client)
    assert result["content"] == REPEATED


def test_iteration_cap(capsys):
    client = FakeClient(
        *[reply(tool_use("query_logs", {"logql": str(i)})) for i in range(MAX_TOOL_ITERATIONS)]
    )
    make_agent(client, FakeOps(), None).send("зациклись")
    assert len(client.requests) == MAX_TOOL_ITERATIONS
    *with_tools, last = client.requests
    assert all(r["tools"] is TOOLS for r in with_tools)
    assert last["tools"] is openai.omit
    assert last["messages"][-1] == {"role": "user", "content": agent_module.FINAL_ANSWER}
    assert str(MAX_TOOL_ITERATIONS) in capsys.readouterr().out


def test_assistant_tool_calls_kept_in_history():
    client = FakeClient(reply(tool_use("queue_status")), done())
    agent = make_agent(client, FakeOps(), None)
    agent.send("очередь?")
    assistant, tool = agent.messages[1:3]
    assert assistant["tool_calls"][0]["function"]["name"] == "queue_status"
    assert tool == {"role": "tool", "tool_call_id": "t1", "content": "ok"}


@pytest.mark.parametrize(
    ("suffix", "media_type"),
    [(".png", "image/png"), (".JPG", "image/jpeg"), (".webp", "image/webp"), (".gif", "image/gif")],
)
def test_image_block(tmp_path: Path, suffix, media_type):
    path = tmp_path / f"panel{suffix}"
    path.write_bytes(b"\x89PNG")
    block = image_block(path)
    data = base64.standard_b64encode(b"\x89PNG").decode()
    assert block == {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}


def test_image_rejects_other_formats(tmp_path: Path):
    path = tmp_path / "panel.bmp"
    path.write_bytes(b"BM")
    with pytest.raises(ValueError, match="bmp"):
        image_block(path)


def test_repl_attaches_image_to_next_message(tmp_path: Path, monkeypatch):
    path = tmp_path / "panel.png"
    path.write_bytes(b"\x89PNG")
    lines = iter([f"/image {path}", "что на графике?", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    client = FakeClient(done())
    agent_module.repl(make_agent(client, FakeOps(), None))
    image, text = client.requests[0]["messages"][1]["content"]
    assert image["image_url"]["url"].startswith("data:image/png;base64,")
    assert text == {"type": "text", "text": "что на графике?"}
