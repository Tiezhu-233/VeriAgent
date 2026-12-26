"""Classification labels are distinct from execution errors."""

import re

CLASSES = ("True", "False", "Unverifiable")
LABELS = {v.lower(): v for v in (*CLASSES, "Mixture")}
LABELS["unknown"] = "Unverifiable"
ANNOTATIONS = {
    "partly true": "Mixture",
    "partly false": "Mixture",
    "no evidence": "Unverifiable",
    "not true": "False",
    "unproven": "Unverifiable",
    "partially true": "Mixture",
}


def normalize_label(value, *, annotation=False):
    if not isinstance(value, str):
        return None
    key = value.strip().casefold()
    return LABELS.get(key) or (ANNOTATIONS.get(key) if annotation else None)


def extract_verdict(text):
    if not isinstance(text, str):
        return None
    match = re.match(
        r"^\s*(?:the claim is\s+)?(?:(?:verdict|label)\s*:\s*)?\**(true|false|mixture|unverifiable|unknown)\**(?=\s*(?:[.:,!。-]|\n|$))",
        text,
        re.I,
    )
    return normalize_label(match[1]) if match else None
