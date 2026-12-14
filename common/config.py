"""Paths and loaders for everything under config/ and data/routes.json."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SYSTEMS_YAML = ROOT / "config" / "systems.yaml"
PRICING_JSON = ROOT / "config" / "pricing.json"
ROUTES_JSON = ROOT / "data" / "routes.json"
DATASET_JSONL = ROOT / "data" / "routing_dataset.jsonl"
RESULTS_DIR = ROOT / "results"


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_systems(path: Path = SYSTEMS_YAML) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_pricing(path: Path = PRICING_JSON) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_routes(path: Path = ROUTES_JSON) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
