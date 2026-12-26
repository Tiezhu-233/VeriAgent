import json
from functools import lru_cache

from src.utils.config_loader import ROOT, load_config

from .contracts import PARAMETERS


@lru_cache
def templates():
    return load_config(ROOT / "config/agent_prompts.yaml")


def system_prompt(allowed):
    t = templates()
    spec = {}
    for name, schema in PARAMETERS.items():
        if name not in allowed:
            continue
        fields = schema.model_json_schema()
        spec[name] = {
            k: v.get("enum") or v.get("type", "optional") for k, v in fields["properties"].items()
        }
        if name == "submit_verdict":
            spec[name]["citations"] = [
                {"evidence_id": "string", "quote": "string", "subclaim_id": "string"}
            ]
    return " ".join(
        [t["system"], t["followup" if "web_search" in allowed else "single"], json.dumps(spec)]
    )
