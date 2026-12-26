"""Model output is untrusted. Only one explicit action may cross this boundary."""

import json
import re
from dataclasses import dataclass

from pydantic import ValidationError

from src.data.labels import extract_verdict

from .contracts import PARAMETERS, Action


@dataclass(frozen=True)
class ParseError:
    code: str


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def normalise_tool_call(obj):
    if not isinstance(obj, dict):
        raise ValueError("object required")
    if set(obj) == {"tool_call"}:
        return normalise_tool_call(obj["tool_call"])
    if "name" in obj:
        if set(obj) - {"name", "arguments"}:
            raise ValueError("extra fields")
        name, args = obj["name"], obj.get("arguments", {})
    elif "verdict" in obj:
        name, args = "submit_verdict", obj
    elif set(obj) <= {"query", "text", "title", "num_results"}:
        name, args = "web_search", obj
    else:
        raise ValueError("missing tool")
    if isinstance(args, str):
        args = json.loads(args, object_pairs_hook=_unique)
    if not isinstance(args, dict):
        raise ValueError("invalid arguments")
    args = args.copy()
    if isinstance(name, str):
        name = name.strip().lower()
    if name == "submit_verdict":
        lowered = {k.lower(): v for k, v in args.items()}
        if len(lowered) != len(args):
            raise ValueError("duplicate parameter")
        args = lowered
    if name == "web_search" and "query" not in args:
        for alias in ("text", "title"):
            if alias in args:
                args["query"] = args.pop(alias)
                break
    return {"name": name, "arguments": args}


def parse_action(text):
    if not isinstance(text, str) or not text.strip():
        return ParseError("empty_output")
    raw = text.strip()
    source = "json"
    fence = re.search(
        r"(?:\x60{3}(?:tool_call|json)?|<tool_call>)\s*(\{.*?\})\s*(?:\x60{3}|</tool_call>)",
        raw,
        re.S,
    )
    if fence:
        if re.search(r"[{}\[\]]", raw[: fence.start()] + raw[fence.end() :]):
            return ParseError("multiple_actions")
        raw, source = fence[1], "legacy"
    try:
        call = re.fullmatch(r"([a-z_]+)\(\s*(\{.*\})\s*\)", raw, re.S)
        if call:
            return Action(
                name=call[1],
                arguments=json.loads(call[2], object_pairs_hook=_unique),
                source="legacy",
            )
        if raw.startswith(("{", "[")):
            obj = json.loads(raw, object_pairs_hook=_unique)
            return Action(**normalise_tool_call(obj), source=source)
        if re.search(r"[{}]", raw):
            return ParseError("bad_json")
        if re.match(r"^needs[_ -]more[_ -]info\b", raw, re.I):
            queries = re.findall(r"(?m)^\s*(?:\d+[.)]|-)\s*(.+)$", raw)
            return Action(
                name="needs_more_info",
                arguments={"missing_fact": "additional evidence", "queries": queries[:3]},
                source="legacy",
            )
        label = extract_verdict(raw)
        if label:
            return Action(
                name="submit_verdict",
                arguments={"verdict": label, "justification": raw},
                source="text",
            )
    except (ValidationError, ValueError, TypeError, RecursionError):
        return ParseError("invalid_action")
    return ParseError("unparsed")


class AgentOutputParser:
    def __init__(self, tool_names=None):
        self.tool_names = tool_names or set(PARAMETERS)

    normalise_tool_call = staticmethod(normalise_tool_call)
    parse_action = staticmethod(parse_action)

    @staticmethod
    def parse_direct_verdict(text):
        a = parse_action(text)
        return (
            a.arguments
            if isinstance(a, Action) and a.name == "submit_verdict"
            else {"verdict": None, "parse_status": "invalid"}
        )

    def parse_tool_call(self, text):
        a = parse_action(text)
        if isinstance(a, Action) and a.source != "text" and a.name in self.tool_names:
            return a.model_dump(exclude={"source"})

    @staticmethod
    def parse_needs_more_info(text):
        a = parse_action(text)
        return (
            a.arguments["queries"]
            if isinstance(a, Action) and a.name == "needs_more_info"
            else None
        )
