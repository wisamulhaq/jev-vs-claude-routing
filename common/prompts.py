"""Prompt building: identical instruction text for both systems (design doc 7.5).

Builders take only the message text and the presented route ids, so no gold or
metadata field can reach a model.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from common.config import load_routes, load_systems, resolve

JEV_MESSAGE_SEPARATOR = "\n\nCustomer message:\n"
CLAUDE_SECTION_SEPARATOR = "\n\n"


def _read_text(path: Path) -> str:
    # Trailing newlines are an editor artefact; strip them so the joins below are exact.
    return path.read_text(encoding="utf-8").rstrip("\n")


@dataclass(frozen=True)
class Templates:
    instructions: str
    claude_output: str
    jev_question: str
    tool_template: dict
    routes: dict
    files: dict  # name -> path, for hashing

    @classmethod
    def load(cls, systems: dict | None = None, routes: dict | None = None) -> "Templates":
        systems = systems or load_systems()
        claude = systems["systems"]["claude-opus"]
        jev = systems["systems"]["jev"]
        if resolve(claude["instructions_file"]) != resolve(jev["instructions_file"]):
            raise ValueError("Both systems must use the same instructions file")
        files = {
            "instructions": resolve(jev["instructions_file"]),
            "claude_output": resolve(claude["output_file"]),
            "jev_question": resolve(jev["question_file"]),
            "tool_template": resolve(claude["tool_template"]),
        }
        return cls(
            instructions=_read_text(files["instructions"]),
            claude_output=_read_text(files["claude_output"]),
            jev_question=_read_text(files["jev_question"]),
            tool_template=json.loads(files["tool_template"].read_text(encoding="utf-8")),
            routes=routes or load_routes(),
            files=files,
        )


def build_instructions(routes_json: dict, presented_order: list[str], template: str) -> str:
    by_id = {r["id"]: r for r in routes_json["routes"]}
    unknown = [r for r in presented_order if r not in by_id]
    if unknown:
        raise ValueError(f"unknown route ids: {unknown}")
    routes = "\n".join(f"- {rid}: {by_id[rid]['description']}" for rid in presented_order)
    rules = "\n".join(f"- {r['id']}: {r['rule']}" for r in routes_json["tie_break_rules"])
    return (
        template.replace("{product}", routes_json["product"])
        .replace("{routes}", routes)
        .replace("{rules}", rules)
    )


def build_jev_prompt(text: str, presented_order: list[str], t: Templates) -> tuple[str, str, list[str]]:
    """Return (context, question, choices)."""
    instructions = build_instructions(t.routes, presented_order, t.instructions)
    return instructions + JEV_MESSAGE_SEPARATOR + text, t.jev_question, list(presented_order)


def build_claude_prompt(text: str, presented_order: list[str], t: Templates) -> tuple[str, str]:
    """Return (system_prompt, user_message)."""
    instructions = build_instructions(t.routes, presented_order, t.instructions)
    return instructions + CLAUDE_SECTION_SEPARATOR + t.claude_output, text


def build_tool(presented_order: list[str], tool_template: dict) -> dict:
    tool = copy.deepcopy(tool_template)
    tool.pop("_build_notes", None)
    schema = tool["input_schema"]
    scores = schema["properties"]["scores"]
    prop_template = next(iter(scores["properties"].values()))
    scores["properties"] = {rid: copy.deepcopy(prop_template) for rid in presented_order}
    scores["required"] = list(presented_order)
    schema["properties"]["route"]["enum"] = list(presented_order)
    schema["properties"] = {k: schema["properties"][k] for k in ("scores", "route", "reason")}
    return tool


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def template_hashes(t: Templates, canonical_order: list[str] | None = None) -> dict:
    """Hashes of the prompt files and of the fully rendered templates before the message is inserted."""
    order = canonical_order or [r["id"] for r in t.routes["routes"]]
    rendered_instr = build_instructions(t.routes, order, t.instructions)
    return {
        "files": {name: sha256_text(p.read_text(encoding="utf-8")) for name, p in t.files.items()},
        "routes_json": sha256_text(json.dumps(t.routes, sort_keys=True)),
        "rendered_canonical": {
            "instructions": sha256_text(rendered_instr),
            "jev_context_prefix": sha256_text(rendered_instr + JEV_MESSAGE_SEPARATOR),
            "jev_question": sha256_text(t.jev_question),
            "claude_system": sha256_text(rendered_instr + CLAUDE_SECTION_SEPARATOR + t.claude_output),
            "claude_tool": sha256_text(json.dumps(build_tool(order, t.tool_template))),
        },
        "canonical_order": order,
    }
