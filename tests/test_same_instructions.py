"""7.12 check 3: byte-identical instruction block for Jev and Claude."""
from common.orders import option_orders
from common.prompts import (
    CLAUDE_SECTION_SEPARATOR, JEV_MESSAGE_SEPARATOR, build_claude_prompt, build_instructions, build_jev_prompt,
)


def test_instruction_block_identical(items, cfg, templates):
    run = cfg["run"]
    for item in items:
        for _, presented in option_orders(item, run["order_seed"], run["extra_orders"]):
            instr = build_instructions(templates.routes, presented, templates.instructions).encode("utf-8")
            context, _, choices = build_jev_prompt(item["text"], presented, templates)
            system, user = build_claude_prompt(item["text"], presented, templates)
            assert context.encode("utf-8") == instr + (JEV_MESSAGE_SEPARATOR + item["text"]).encode("utf-8")
            assert system.encode("utf-8") == instr + (CLAUDE_SECTION_SEPARATOR + templates.claude_output).encode("utf-8")
            assert user == item["text"]
            assert choices == presented


def test_routes_rendered_in_presented_order(templates):
    order = ["sales", "billing", "account_access", "technical"]
    text = build_instructions(templates.routes, order, templates.instructions)
    positions = [text.index(f"- {r}: ") for r in order]
    assert positions == sorted(positions)
    assert "{" not in text and "}" not in text
    for rule in templates.routes["tie_break_rules"]:
        assert f"- {rule['id']}: {rule['rule']}" in text
