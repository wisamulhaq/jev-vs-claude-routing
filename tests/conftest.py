import json
import random

import httpx
import pytest
from anthropic.types import Message

from common.config import load_pricing, load_systems
from common.dataset import load_dataset
from common.prompts import Templates
from runners.jev_adapter import JevAdapter
from runners.run_claude import ClaudeRunner
from runners.run_jev import JevRunner


def pytest_addoption(parser):
    parser.addoption("--live", action="store_true", help="make one real API call per system")


def pytest_configure(config):
    config.addinivalue_line("markers", "live: makes real, paid API calls (needs --live)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--live"):
        return
    skip = pytest.mark.skip(reason="live API call; run with --live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def cfg():
    return load_systems()


@pytest.fixture(scope="session")
def pricing():
    return load_pricing()


@pytest.fixture(scope="session")
def templates(cfg):
    return Templates.load(cfg)


@pytest.fixture(scope="session")
def items():
    return load_dataset()


class FakeJevTransport:
    """httpx handler returning a TypeSafe-shaped Choice answer; records every request body."""

    def __init__(self, seed=0):
        self.bodies = []
        self.rng = random.Random(seed)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        choices = list(body["questions"]["route"]["criteria"])
        w = [self.rng.random() for _ in choices]
        probs = {c: round(x / sum(w), 2) for c, x in zip(choices, w)}
        top = max(probs, key=probs.get)
        return httpx.Response(200, json={
            "model": "jev-1.14.0",
            "answers": {"route": {"type": "choice", "choice": top, "confidence": 0.5, "probabilities": probs}},
            "usage": {"input_tokens": 600, "output_tokens": 30},
        })


def make_fake_jev_adapter(cfg, transport=None):
    transport = transport or FakeJevTransport()
    client = httpx.Client(transport=httpx.MockTransport(transport))
    return JevAdapter(cfg["systems"]["jev"], api_key="test-key-not-real", http_client=client), transport


def make_message(tool_input, model="claude-opus-4-7", content=None, input_tokens=1100, output_tokens=90):
    return Message.model_validate({
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content if content is not None else [
            {"type": "tool_use", "id": "toolu_test", "name": "route_decision", "input": tool_input}
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    })


class FakeAnthropic:
    """Stands in for anthropic.Anthropic; records kwargs of every messages.create call."""

    def __init__(self, tool_input_fn=None):
        self.calls = []
        self.tool_input_fn = tool_input_fn or self._default

    @staticmethod
    def _default(kwargs):
        ids = kwargs["tools"][0]["input_schema"]["properties"]["route"]["enum"]
        scores = {r: (0.7 if i == 0 else 0.3 / (len(ids) - 1)) for i, r in enumerate(ids)}
        return {"scores": scores, "route": ids[0], "reason": "test"}

    @property
    def messages(self):
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return make_message(self.tool_input_fn(kwargs))


@pytest.fixture
def fake_runners(cfg, templates, pricing):
    adapter, transport = make_fake_jev_adapter(cfg)
    claude_client = FakeAnthropic()
    runners = {
        "jev": JevRunner(cfg, templates, pricing, adapter=adapter, sleep=lambda s: None),
        "claude-opus": ClaudeRunner(cfg, templates, pricing, client=claude_client, sleep=lambda s: None),
    }
    return runners, transport, claude_client
