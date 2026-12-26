import json
from pathlib import Path

from src.data.loaders import iter_objects
from src.utils.config_loader import load_config


def parse_multiline_json(in_path, quarantine=None):
    return [row for _, row in iter_objects(in_path, quarantine=quarantine)]


def save_jsonl(list_obj, out_path):
    path = Path(out_path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf8") as f:
        for obj in list_obj:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    paths = load_config()["paths"]
    out = Path(paths["processed_dataset"])
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.with_suffix(".bad.jsonl").open("w", encoding="utf8") as bad:
        save_jsonl(parse_multiline_json(paths["raw_dataset"], bad), out)


if __name__ == "__main__":
    main()
