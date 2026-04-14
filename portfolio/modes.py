"""Portfolio mode rules for conservative, risky, and model-driven baskets."""

from __future__ import annotations


MODE_RULES = {
    "Conservative": {"min_confidence": 0.60, "weight_multiplier": 0.8, "allow_shorts": False},
    "Risky": {"min_confidence": 0.45, "weight_multiplier": 1.2, "allow_shorts": True},
    "Model-Driven": {"min_confidence": 0.35, "weight_multiplier": 1.0, "allow_shorts": True},
}


def get_mode_rules(mode: str) -> dict:
    return MODE_RULES.get(mode, MODE_RULES["Conservative"]).copy()
