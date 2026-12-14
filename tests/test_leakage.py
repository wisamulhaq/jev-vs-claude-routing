"""7.12 check 2: no gold or metadata reaches a model."""
import json

from common.dataset import SCORING_ONLY_FIELDS
from common.orders import option_orders
from common.prompts import build_claude_prompt, build_jev_prompt, build_tool
from runners.jev_adapter import build_request

FIELD_NAMES = ("gold_label", "decoy_label", "acceptable_labels", "case_type", "rationale")


def rendered_payloads(item, cfg, templates):
    run = cfg["run"]
    for _, presented in option_orders(item, run["order_seed"], run["extra_orders"]):
        context, question, choices = build_jev_prompt(item["text"], presented, templates)
        system, user = build_claude_prompt(item["text"], presented, templates)
        tool = build_tool(presented, templates.tool_template)
        yield json.dumps(build_request("m", context, question, choices), ensure_ascii=False)
        yield json.dumps({"system": system, "user": user, "tool": tool}, ensure_ascii=False)


def test_no_leakage_in_any_rendered_prompt(items, cfg, templates):
    failures = []
    for item in items:
        for payload in rendered_payloads(item, cfg, templates):
            if item["rationale"] and item["rationale"] in payload:
                failures.append((item["id"], "rationale"))
            if item["case_type"] in payload:
                failures.append((item["id"], f"case_type {item['case_type']}"))
            if item["id"] in payload:
                failures.append((item["id"], "item id"))
            for name in FIELD_NAMES:
                if name in payload:
                    failures.append((item["id"], f"field name {name}"))
    assert not failures, failures[:20]


def test_runners_send_only_text_and_options(items, fake_runners):
    """Poison every scoring-only field; none of the poison may appear in what is sent."""
    runners, jev_transport, claude_client = fake_runners
    meta = {"run_id": "t", "run_name": "smoke", "prompt_version": "v1", "dataset_version": "v1.0"}
    item = dict(next(i for i in items if i["test"] == "T4"))
    for f in SCORING_ONLY_FIELDS:
        item[f] = f"POISON_{f.upper()}"
    for system, runner in runners.items():
        runner.run_call(item, item["options"], "canonical", 0, meta)
    sent = json.dumps(jev_transport.bodies) + json.dumps(claude_client.calls, default=str)
    assert "POISON_" not in sent
    assert item["id"] not in sent
    assert item["text"] in sent
