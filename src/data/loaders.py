"""Shared loading for Qwen chat arrays, Full Fact JSONL and legacy multiline objects."""

import json
import re
from datetime import date
from pathlib import Path

from .labels import extract_verdict, normalize_label
from .records import ClaimInput, Record, Reference

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "Qwen2-VL/data_qwen/test_qwen.json"


def iter_objects(path, format="auto", quarantine=None):
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    decoder = json.JSONDecoder()
    pos = 0
    if format not in ("auto", "json", "jsonl", "qwen"):
        raise ValueError(f"{path}: invalid format")
    array = text.lstrip().startswith("[")
    if array or format in ("json", "qwen"):
        try:
            rows = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{exc.lineno}: {exc.msg}") from exc
        if not isinstance(rows, list) or format == "jsonl":
            raise ValueError(f"{path}:1: expected {format}")
        yield from enumerate(rows, 1)
        return
    line = 1
    while pos < len(text):
        start = pos
        while pos < len(text) and text[pos].isspace():
            pos += 1
        line += text.count("\n", start, pos)
        if pos == len(text):
            break
        try:
            row, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError as exc:
            if quarantine is None:
                raise ValueError(f"{path}:{exc.lineno}: {exc.msg}") from exc
            nxt = re.search(r"(?m)^[ \t]*\{", text[pos + 1 :])
            end = pos + 1 + nxt.start() if nxt else len(text)
            quarantine.write(
                json.dumps({"line": line, "error": exc.msg, "raw": text[pos:end]}) + "\n"
            )
        else:
            yield line, row
        line += text.count("\n", pos, end)
        pos = end


def image_id(path):
    match = re.search(r"(?:^|[/\\])blur_([^/\\]+)_\d+\.[^./\\]+$", str(path))
    return match[1] if match else None


def identifier(row, images=(), mapped=None):
    value = row.get("claim_id", row.get("id", mapped))
    if "claim_id" not in row and "id" not in row and value is None:
        candidates = {image_id(i) for i in images} - {None}
        if len(candidates) == 1:
            value = candidates.pop()
    if isinstance(value, bool) or not isinstance(value, (int, str)) or not str(value).strip():
        raise ValueError("missing or ambiguous claim_id")
    return str(value).strip()


def resolve_image(raw, root, path):
    rel = Path(str(raw).replace("\\", "/"))
    if rel.is_absolute():
        candidates = {rel}
    else:
        roots = [Path(root)] if root else [path.parent, ROOT]
        if not root and rel.parts[:2] == ("..", "data"):
            roots.append(ROOT / "Qwen2-VL")
        candidates = {(base / rel).resolve() for base in roots}
    existing = {p for p in candidates if p.is_file()}
    if len(existing) > 1:
        raise ValueError("ambiguous image path")
    for p in existing:
        try:
            with p.open("rb") as stream:
                if not stream.read(1):
                    continue
            try:
                from PIL import Image
            except ImportError:
                return str(p)
            with Image.open(p) as im:
                im.verify()
            return str(p)
        except (OSError, ValueError):
            pass
    return None


def _content(msg):
    value = msg.get("content", [])
    return [{"type": "text", "text": value}] if isinstance(value, str) else value


def adapt(row, path, image_policy="optional", root=None, given=False, mapped=None):
    if not isinstance(row, dict):
        raise ValueError("expected object")
    messages = row.get("messages", [])
    user = next((_content(m) for m in messages if m.get("role") == "user"), [])
    answer = next((_content(m) for m in messages if m.get("role") == "assistant"), [])
    prompt = "\n".join(p["text"] for p in user if p.get("type") == "text")
    reference = (
        "\n".join(p["text"] for p in answer if p.get("type") == "text")
        or row.get("reference_text")
        or row.get("answer")
        or row.get("ground_truth")
        or ""
    )
    raw = row.get(
        "raw_label",
        row.get("label", row.get("verdict", row.get("claim_label", row.get("binary_label")))),
    )
    label = (
        normalize_label(row.get("label", raw), annotation=True)
        if raw is not None
        else extract_verdict(reference)
    )
    ref = Reference(
        raw if raw is not None else reference.partition(".")[0][:50],
        label,
        reference,
        row.get("annotation_source") or row.get("url"),
        "label" if raw is not None else "answer",
    )
    sources = ()
    if messages:
        before, delimiter, after = prompt.rpartition("=== Claim to Verify ===")
        if not delimiter and "=== Retrieved Evidence ===" in prompt:
            raise ValueError("missing claim section")
        text = re.split(
            r"\n+\s*(?:Determine the truthfulness|Based on the evidence|Rules \(strict\))",
            after,
            flags=re.I,
        )[0]
        text = re.sub(r"^\s*Claim:\s*", "", text).strip()
        if given and delimiter:
            sources = tuple(
                {
                    "title": t,
                    "content": c,
                    "url": u,
                    "kind": "snippet" if c.startswith("Evidence related to:") else "passage",
                    "given": True,
                }
                for t, c, u in re.findall(r"Title: (.*?)\nContent: (.*?)\nURL: (\S+)", before, re.S)
            )
    else:
        text = row.get("claim", row.get("text"))
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty claim")
    images = [p.get("image") for p in user if p.get("type") == "image"]
    for key in ("image_refs", "image", "image_path", "screenshot_path"):
        value = row.get(key)
        if value:
            images.extend(value if isinstance(value, list) else [value])
    images = list(dict.fromkeys(v for v in images if isinstance(v, str) and v))
    key = identifier(row, images, mapped)
    refs = tuple(
        dict.fromkeys(
            p
            for i in images
            if not i.startswith(("http:", "https:", "data:"))
            and (p := resolve_image(i, root, path))
        )
    )
    if image_policy == "required" and (not refs or len(refs) != len(images)):
        raise ValueError(f"{key}: image_missing")
    as_of = row.get("as_of")
    if as_of:
        date.fromisoformat(as_of[:10])
    return Record(
        ClaimInput(
            key,
            text.strip(),
            refs if image_policy != "disabled" else (),
            as_of,
            bool(images),
            bool(refs),
            len(refs) < len(images),
        ),
        ref,
        sources,
    )


def load_records(
    path=DEFAULT_INPUT,
    format="auto",
    image_policy="optional",
    limit=None,
    *,
    root=None,
    given=False,
    id_map=None,
):
    path = Path(path)
    if image_policy not in ("optional", "disabled", "required"):
        raise ValueError("invalid image policy")
    if limit is not None and limit <= 0:
        raise ValueError(f"{path}: invalid limit")
    rows = []
    seen = set()
    for n, row in iter_objects(path, format):
        try:
            item = adapt(row, path, image_policy, root, given, (id_map or {}).get(str(n)))
            if item.claim.claim_id in seen:
                raise ValueError(f"duplicate claim_id {item.claim.claim_id}")
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
        rows.append(item)
        seen.add(item.claim.claim_id)
        if len(rows) == limit:
            break
    if not rows:
        raise ValueError(f"{path}:1: empty dataset")
    return rows
