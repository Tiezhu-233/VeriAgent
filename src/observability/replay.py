"""Fixtures are indexed by case and exact request. Misses never fall through to the network."""

import json
from pathlib import Path

from src.agent.budget import Stop


class Replay:
    def __init__(self, path):
        self.data = json.loads(Path(path).read_text(encoding="utf8"))

    def response(self, key, kind, request):
        try:
            value = self.data[key][kind][request]
        except (KeyError, IndexError, TypeError):
            raise Stop("replay_miss") from None
        if isinstance(value, dict) and "error" in value:
            if value["error"] == "provider_timeout":
                raise TimeoutError()
            raise Stop("provider_error")
        return value
