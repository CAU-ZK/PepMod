"""Shared path and seed definitions for the PepMod source release."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (123, 2024, 3407, 42, 7)


def training_defaults(root: Path = ROOT) -> dict:
    """Read argparse defaults from the training entry point."""
    tree = ast.parse((root / "model/train.py").read_text(encoding="utf-8"))
    defaults = {}
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument" and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            continue
        name = str(node.args[0].value).lstrip("-").replace("-", "_")
        for keyword in node.keywords:
            if keyword.arg == "default":
                try:
                    defaults[name] = ast.literal_eval(keyword.value)
                except (TypeError, ValueError):
                    pass
    return defaults
