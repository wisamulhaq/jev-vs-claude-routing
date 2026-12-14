"""7.12 check 5: tool schema follows the presented order; forbidden Claude params are never sent."""
from common.orders import option_orders
from common.prompts import build_tool
from runners.run_claude import FORBIDDEN_PARAMS
from tests.conftest import make_message


def test_tool_schema_matches_presented_order(items, cfg, templates):
    run = cfg["run"]
    for item in items:
        for _, presented in option_orders(item, run["order_seed"], run["extra_orders"]):
            tool = build_tool(presented, templates.tool_template)
            schema = tool["input_schema"]
            assert tool["name"] == "route_decision"
            assert list(schema["properties"]) == ["scores", "route", "reason"]
            scores = schema["properties"]["scores"]
            assert list(scores["properties"]) == presented
            assert scores["required"] == presented
            assert scores["additionalProperties"] is False
            assert schema["properties"]["route"]["enum"] == presented
            assert "_build_notes" not in tool


def test_template_not_mutated(templates):
    build_tool(["sales", "billing"], templates.tool_template)
    assert "__ROUTE_ID__" in templates.tool_template["input_schema"]["properties"]["scores"]["properties"]


def test_claude_request_has_no_forbidden_params(items, fake_runners, cfg):
    runners, _, client = fake_runners
    meta = {"run_id": "t", "run_name": "smoke", "prompt_version": "v1", "dataset_version": "v1.0"}
    item = items[0]
    runners["claude-opus"].run_call(item, item["options"], "canonical", 0, meta)
    kwargs = client.calls[-1]
    assert not FORBIDDEN_PARAMS & set(kwargs)
    assert kwargs["model"] == runners["claude-opus"].model
    assert kwargs["tool_choice"] == {"type": "tool", "name": "route_decision"}
    assert kwargs["messages"] == [{"role": "user", "content": item["text"]}]
    assert set(kwargs) == {"model", "max_tokens", "system", "messages", "tools", "tool_choice"}


def test_thinking_block_is_flagged(items, fake_runners):
    runners, _, client = fake_runners
    tool = {"type": "tool_use", "id": "t", "name": "route_decision",
            "input": {"scores": {"billing": 0.9, "technical": 0.1}, "route": "billing", "reason": "r"}}
    client.create = lambda **kw: make_message(None, content=[
        {"type": "thinking", "thinking": "hmm", "signature": "s"}, tool])
    meta = {"run_id": "t", "run_name": "smoke", "prompt_version": "v1", "dataset_version": "v1.0"}
    rec = runners["claude-opus"].run_call(items[0], items[0]["options"], "canonical", 0, meta)
    assert "thinking_present" in rec["flags"]
