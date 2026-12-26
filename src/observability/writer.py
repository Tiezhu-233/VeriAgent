import json
from pathlib import Path

from src.utils.config_loader import redact


def append(path, item):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(redact(item), ensure_ascii=False) + "\n")
        f.flush()


def write(path, item):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(redact(item), ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)
