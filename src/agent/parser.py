import json
import logging
import re
from typing import Any, Dict, List, Optional, Set


class AgentOutputParser:
    """Parse and normalize model outputs for tool-calling and fallback verdicts."""
    MAX_JUSTIFICATION_CHARS = 3000

    def __init__(self, tool_names: Optional[Set[str]] = None):
        self.tool_names = set(tool_names or {
            "web_search",
            "fetch_page_content",
            "verify_image",
            "submit_verdict",
        })

    def parse_direct_verdict(self, text: str) -> Dict[str, Any]:
        text = text.strip()
        verdict = "Unverifiable"
        label_map = {
            "true": "True",
            "false": "False",
            "mixture": "Mixture",
            "unverifiable": "Unverifiable",
            "unknown": "Unverifiable",
        }

        first_word = re.split(r"[\s\.,:]", text)[0].lower().strip()
        if first_word in label_map:
            verdict = label_map[first_word]
        else:
            snippet = text[:120].lower()
            for raw_label, mapped in label_map.items():
                if re.search(rf"\b{raw_label}\b", snippet):
                    verdict = mapped
                    break

        return {
            "verdict": verdict,
            "justification": self.clean_justification(text),
            "confidence": 0.7,
        }

    @classmethod
    def clean_justification(cls, text: str, max_chars: int = MAX_JUSTIFICATION_CHARS) -> str:
        if text is None:
            return ""
        stripped = str(text).strip()
        stripped = re.sub(
            r'^\s*(?:(?:i\s+(?:apologize|apologise|am\s+sorry)|sorry)\b[^.\n]*[.\n]\s*)+',
            "",
            stripped,
            flags=re.IGNORECASE,
        ).strip()
        stripped = re.sub(
            r'^\s*here\s+is\s+the\s+(?:corrected|revised|updated)\s+response\s*:\s*',
            "",
            stripped,
            flags=re.IGNORECASE,
        ).strip()
        if max_chars and len(stripped) > max_chars:
            stripped = cls._truncate_safely(stripped, max_chars)
        return stripped

    @staticmethod
    def _truncate_safely(text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        cut = text[:max_chars]
        sentence_breaks = [cut.rfind(". "), cut.rfind("! "), cut.rfind("? "), cut.rfind("。")]
        sentence_idx = max(sentence_breaks)
        if sentence_idx >= int(max_chars * 0.6):
            return cut[:sentence_idx + 1].rstrip()
        space_idx = cut.rfind(" ")
        if space_idx >= int(max_chars * 0.8):
            return cut[:space_idx].rstrip()
        return cut.rstrip() + "..."

    def parse_needs_more_info(self, text: str) -> Optional[List[str]]:
        lower = text.lower().strip()
        if not re.search(r"\bneeds[_\s-]*more[_\s-]*info\b", lower):
            return None

        queries: List[str] = []
        header_patterns = [
            r"search\s+quer(?:ies|y)",
            r"(?:precise|possible|suggested)\s+search\s+quer(?:ies|y)",
            r"queries?\s+could\s+include",
            r"try\s+search(?:ing)?(?:\s+for)?",
        ]

        for header_pat in header_patterns:
            sq_match = re.search(
                rf"{header_pat}\s*:\s*\n?(.*)",
                text,
                re.IGNORECASE | re.DOTALL,
            )
            if not sq_match:
                continue
            block = sq_match.group(1)
            for m in re.finditer(r"^\s*\d+[\.)]\s*(.+)", block, re.MULTILINE):
                q = m.group(1).strip().strip('"\'')
                if q and len(q) >= 5:
                    queries.append(q)
            if queries:
                break

        if not queries:
            for m in re.finditer(r"^\s*\d+[\.)]\s*(.+)", text, re.MULTILINE):
                q = m.group(1).strip().strip('"\'')
                if q and len(q) >= 5:
                    queries.append(q)

        if not queries:
            for m in re.finditer(r'["\u201c](.+?)["\u201d]', text):
                q = m.group(1).strip()
                ql = q.lower()
                if len(q) >= 8 and not re.fullmatch(
                    r"(name|arguments|verdict|justification|confidence|submit_verdict|tool_call)",
                    ql,
                ):
                    if not re.search(r'^\s*[\{\}\[\]":,]+\s*$', q):
                        queries.append(q)

        cleaned: List[str] = []
        for q in queries:
            ql = q.strip().lower()
            if not ql:
                continue
            if ql in {"submit_verdict", "arguments", "name", "verdict", "justification", "confidence"}:
                continue
            if len(ql) < 5:
                continue
            cleaned.append(q)

        return cleaned[:2] if cleaned else None

    @staticmethod
    def looks_like_submit_verdict_attempt(text: str) -> bool:
        if not text:
            return False
        lower = text.lower()
        if "submit_verdict" in lower:
            return True
        if "verdict:" in lower and "justification" in lower:
            return True
        if re.search(r'"name"\s*:\s*"submit_verdict"', text, re.IGNORECASE):
            return True
        return False

    def parse_tool_call(self, text: str) -> Optional[Dict[str, Any]]:
        raw = None

        pattern = r"```tool_call\s*\n?(.*?)\n?```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            raw = match.group(1).strip()
        else:
            pattern2 = r"```tool_call\s*\n?([\s\S]*?)$"
            match2 = re.search(pattern2, text)
            if match2:
                candidate = match2.group(1).strip()
                brace_depth = 0
                json_end = -1
                for i, ch in enumerate(candidate):
                    if ch == '{':
                        brace_depth += 1
                    elif ch == '}':
                        brace_depth -= 1
                        if brace_depth == 0:
                            json_end = i + 1
                            break
                if json_end > 0:
                    raw = candidate[:json_end].strip()

        if raw is not None:
            brace_depth = 0
            json_end = -1
            for i, ch in enumerate(raw):
                if ch == '{':
                    brace_depth += 1
                elif ch == '}':
                    brace_depth -= 1
                    if brace_depth == 0:
                        json_end = i + 1
                        break
            if json_end > 0:
                raw = raw[:json_end].strip()

        if raw is None:
            for tname in self.tool_names:
                pat = rf'{tname}\s*\(\s*(\{{.*?\}})\s*\)'
                m = re.search(pat, text, re.DOTALL)
                if m:
                    raw = m.group(1).strip()
                    try:
                        args = json.loads(raw)
                        return self.normalise_tool_call({"name": tname, "arguments": args})
                    except json.JSONDecodeError:
                        pass

        if raw is None:
            jm = re.search(r"```json\s*\n?(.*?)\n?```", text, re.DOTALL | re.IGNORECASE)
            if jm:
                raw = jm.group(1).strip()
            else:
                jm2 = re.search(r"```json\s*\n?([\s\S]*?)$", text, re.IGNORECASE)
                if jm2:
                    candidate = jm2.group(1).strip()
                    brace_depth = 0
                    json_end = -1
                    for i, ch in enumerate(candidate):
                        if ch == "{":
                            brace_depth += 1
                        elif ch == "}":
                            brace_depth -= 1
                            if brace_depth == 0:
                                json_end = i + 1
                                break
                    if json_end > 0:
                        raw = candidate[:json_end].strip()

        if raw is None:
            brace_start = text.find("{")
            if brace_start != -1:
                candidate = text[brace_start:]
                brace_depth = 0
                json_end = -1
                for i, ch in enumerate(candidate):
                    if ch == "{":
                        brace_depth += 1
                    elif ch == "}":
                        brace_depth -= 1
                        if brace_depth == 0:
                            json_end = i + 1
                            break
                if json_end > 0:
                    raw = candidate[:json_end].strip()

        if raw is None:
            if self.looks_like_submit_verdict_attempt(text):
                vm = re.search(
                    r'"?verdict"?\s*:\s*"?(true|false|mixture|unverifiable|unknown|needs[_\s-]*more[_\s-]*info)"?',
                    text,
                    re.IGNORECASE,
                )
                jm = re.search(r'"?justification"?\s*:\s*"?(.*)', text, re.IGNORECASE | re.DOTALL)
                if vm:
                    verdict_raw = vm.group(1).strip().lower()
                    justification = self.clean_justification(jm.group(1) if jm else "")
                    return self.normalise_tool_call({
                        "name": "submit_verdict",
                        "arguments": {
                            "verdict": verdict_raw,
                            "justification": justification,
                        },
                    })
            return None

        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                if "name" in parsed:
                    return self.normalise_tool_call(parsed)
                guessed = self.guess_tool_from_args(parsed)
                if guessed:
                    return self.normalise_tool_call({"name": guessed, "arguments": parsed})
        except json.JSONDecodeError:
            pass

        for tname in self.tool_names:
            pat = rf'^{tname}\s*[\n]?\s*(\{{.*\}})\s*$'
            m = re.match(pat, raw, re.DOTALL)
            if m:
                try:
                    args = json.loads(m.group(1).strip())
                    return self.normalise_tool_call({"name": tname, "arguments": args})
                except json.JSONDecodeError:
                    pass

        for tname in self.tool_names:
            pat = rf'^{tname}\s*[,\n]'
            m = re.match(pat, raw, re.DOTALL)
            if m:
                remainder = raw[m.end():].strip()
                args = self.parse_yaml_like_args(remainder)
                if args:
                    return self.normalise_tool_call({"name": tname, "arguments": args})

        lines = raw.strip().splitlines()
        if lines:
            first = lines[0].strip().rstrip(',').strip()
            if first in self.tool_names:
                remainder = "\n".join(lines[1:]).strip()
                try:
                    args = json.loads(remainder)
                    return self.normalise_tool_call({"name": first, "arguments": args})
                except (json.JSONDecodeError, ValueError):
                    pass
                args = self.parse_yaml_like_args(remainder)
                if args:
                    return self.normalise_tool_call({"name": first, "arguments": args})

        sv = re.search(r"\bsubmit\s*verdict\b", text, re.IGNORECASE)
        if sv:
            vm = re.search(
                r"\bverdict\s*:\s*(true|false|mixture|unverifiable|unknown|needs[_\s-]*more[_\s-]*info)\b",
                text,
                re.IGNORECASE,
            )
            jm = re.search(r"\bjustification\s*:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
            if vm:
                verdict_raw = vm.group(1).strip().lower()
                justification = self.clean_justification(jm.group(1) if jm else "")
                return self.normalise_tool_call({
                    "name": "submit_verdict",
                    "arguments": {
                        "verdict": verdict_raw,
                        "justification": justification,
                    },
                })

        return None

    def normalise_tool_call(self, call: Dict[str, Any]) -> Dict[str, Any]:
        name_raw = str(call.get("name", "")).strip()
        name = name_raw if name_raw in self.tool_names else name_raw.lower()
        args_raw = call.get("arguments", {})
        args = args_raw if isinstance(args_raw, dict) else {}

        if name == "submit_verdict":
            lowered = {str(k).lower(): v for k, v in args.items()}
            normalised = {}
            if "verdict" in lowered:
                normalised["verdict"] = lowered["verdict"]
            if "justification" in lowered:
                normalised["justification"] = lowered["justification"]
            if "confidence" in lowered:
                normalised["confidence"] = lowered["confidence"]
            args = normalised

        return {"name": name, "arguments": args}

    def log_parser_self_check(self, logger: logging.Logger) -> None:
        samples = [
            "```tool_call\n{\"name\":\"submit_verdict\",\"arguments\":{\"verdict\":\"True\",\"justification\":\"x\"}}\n```",
            "```json\n{\"name\":\"submit_verdict\",\"arguments\":{\"verdict\":\"True\",\"justification\":\"x\"}}\n```",
            "Submit Verdict\nVerdict: True\nJustification: x",
        ]
        ok = 0
        for sample in samples:
            parsed = self.parse_tool_call(sample)
            if parsed and parsed.get("name") == "submit_verdict":
                ok += 1
        logger.info("tool_call parser self-check: %d/%d patterns supported", ok, len(samples))

    def guess_tool_from_args(self, args: dict) -> Optional[str]:
        keys = set(args.keys())
        if "query" in keys or "title" in keys or "text" in keys:
            return "web_search"
        if "url" in keys:
            return "fetch_page_content"
        if "verdict" in keys:
            return "submit_verdict"
        if "focus" in keys:
            return "verify_image"
        return None

    @staticmethod
    def parse_yaml_like_args(text: str) -> Optional[Dict[str, Any]]:
        result = {}
        text = text.strip().strip('{}').strip()
        if not text:
            return None

        for m in re.finditer(
            r'(\w+)\s*:\s*("(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|\d+(?:\.\d+)?|\w+)',
            text
        ):
            key = m.group(1)
            val = m.group(2).strip()
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                val = val[1:-1]
            else:
                try:
                    val = int(val)
                except ValueError:
                    try:
                        val = float(val)
                    except ValueError:
                        pass
            result[key] = val

        return result if result else None

    @staticmethod
    def strip_post_tool_hallucination(text: str) -> str:
        tc_start = text.find("```tool_call")
        if tc_start == -1:
            return text

        block_start = tc_start + len("```tool_call")
        brace_depth = 0
        json_end = -1
        for i in range(block_start, len(text)):
            if text[i] == '{':
                brace_depth += 1
            elif text[i] == '}':
                brace_depth -= 1
                if brace_depth == 0:
                    json_end = i
                    break

        if json_end == -1:
            return text

        pos = json_end + 1
        while pos < len(text) and text[pos] in '`\n\r \t':
            pos += 1

        pre_block = text[:tc_start].rstrip()
        json_content = text[block_start:json_end + 1].strip()
        clean = f"{pre_block}\n```tool_call\n{json_content}\n```" if pre_block else f"```tool_call\n{json_content}\n```"
        return clean.strip()

    def extract_plain_verdict(self, text: str) -> Optional[Dict[str, Any]]:
        verdict_values = ["True", "False", "Mixture", "Unverifiable"]
        verdict_alt = "|".join(verdict_values)

        label_map = {
            "true": "True",
            "false": "False",
            "mixture": "Mixture",
            "unverifiable": "Unverifiable",
            "unknown": "Unverifiable",
        }
        stripped = (text or "").strip()
        stripped_wo_preface = self.clean_justification(stripped, max_chars=0)
        insufficiency_patterns = [
            r"\bneed(?:s)?\s+more\s+info(?:rmation)?\b",
            r"\binsufficient\s+evidence\b",
            r"\bnot\s+enough\s+evidence\b",
            r"\binsufficient\s+data\b",
            r"\bnot\s+enough\s+data\b",
            r"\bcannot\s+(?:verify|confirm|determine|conclude)\b",
            r"\bunable\s+to\s+(?:verify|confirm|determine|conclude)\b",
            r"\bwithout\s+(?:more|further|additional)\s+(?:data|evidence|information)\b",
        ]
        has_insufficient_signal = any(
            re.search(p, stripped, re.IGNORECASE) for p in insufficiency_patterns
        )

        for candidate_text in (stripped_wo_preface, stripped):
            if not candidate_text:
                continue
            first_token = re.split(r"[\s\.,:;\-\)\]]+", candidate_text, maxsplit=1)[0]
            mapped = label_map.get(first_token.lower())
            if mapped:
                if has_insufficient_signal and mapped in {"True", "False", "Mixture"}:
                    mapped = "Unverifiable"
                rest = candidate_text[len(first_token):].strip(" \n\t-:,.")
                justification = self.clean_justification(rest)
                return {
                    "verdict": mapped,
                    "justification": justification,
                    "confidence": 0.55,
                }

        prefixed_patterns = [
            rf"(?:corrected\s+response|final\s+verdict|updated\s+verdict)\s*[:\-\n]+\s*({verdict_alt})\b",
            rf"(?:based\s+on\s+the\s+available\s+evidence|in\s+conclusion)\s*[:,]?\s*({verdict_alt})\b",
        ]
        for pat in prefixed_patterns:
            pm = re.search(pat, stripped, re.IGNORECASE | re.DOTALL)
            if pm:
                matched = pm.group(1).strip()
                for value in verdict_values:
                    if matched.lower() == value.lower():
                        return {
                            "verdict": value,
                            "justification": self.clean_justification(stripped),
                            "confidence": 0.55,
                        }

        patterns = [
            rf"===\s*VERDICT\s*:\s*[\"']?({verdict_alt})[\"']?",
            rf"verdict\s*(?:is|:)\s*[\"']?({verdict_alt})[\"']?",
            rf"I\s+conclude\s+.*?\b({verdict_alt})\b",
            rf"(?:classify|categorize|deem|regard)\w*\s+.{{0,40}}as\s+\*?\*?({verdict_alt})\b",
            rf"claim\b.{{0,200}}\bis\s+(?:actually\s+|indeed\s+|clearly\s+)?\*?\*?({verdict_alt})\b",
            rf"(?:assertion|statement)\b.{{0,200}}\bis\s+(?:actually\s+|indeed\s+)?\*?\*?({verdict_alt})\b",
        ]

        indirect_patterns = [
            (rf"claim\b.{{0,200}}\bis\s+(?:actually\s+|indeed\s+|clearly\s+)?incorrect\b", "False"),
            (rf"claim\b.{{0,200}}\bis\s+(?:actually\s+|indeed\s+)?not\s+(?:correct|true|accurate|supported|substantiated)\b", "False"),
            (rf"claim\b.{{0,200}}\bis\s+(?:actually\s+|indeed\s+|clearly\s+)?(?:inaccurate|unfounded|unsupported|unsubstantiated|misleading|overstated|exaggerated|baseless|false)\b", "False"),
            (rf"claim\b.{{0,200}}\b(?:should\s+be\s+(?:deemed|regarded|considered|categorized|classified)\s+(?:as\s+)?)({verdict_alt})\b", None),
            (rf"claim\b.{{0,200}}\bis\s+(?:actually\s+|indeed\s+|clearly\s+)?(?:accurate|correct|supported|substantiated|well-founded|valid)\b", "True"),
            (rf"(?:rendering|making)\s+it\s+({verdict_alt})\b", None),
        ]

        matched_verdict = None
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE | re.DOTALL)
            if m:
                matched_verdict = m.group(1).strip().strip("\"'*")
                break

        if matched_verdict is None:
            for pat, mapped in indirect_patterns:
                m = re.search(pat, text, re.IGNORECASE | re.DOTALL)
                if m:
                    if mapped is not None:
                        matched_verdict = mapped
                    elif m.lastindex:
                        matched_verdict = m.group(1).strip().strip("\"'*")
                    break

        if matched_verdict is None:
            if has_insufficient_signal:
                return {
                    "verdict": "Unverifiable",
                    "justification": self.clean_justification(stripped),
                    "confidence": 0.5,
                }
            return None

        for value in verdict_values:
            if matched_verdict.lower() == value.lower():
                matched_verdict = value
                break

        if has_insufficient_signal and matched_verdict in {"True", "False", "Mixture"}:
            matched_verdict = "Unverifiable"

        justification = ""
        just_patterns = [
            r"justification\s*:\s*[\"']?(.*?)[\"']?\s*(?:\n|$)",
            r"because\s+(.*?)(?:\.\s|\n|$)",
            r"reason\s*:\s*(.*?)(?:\.\s|\n|$)",
        ]
        for jp in just_patterns:
            jm = re.search(jp, text, re.IGNORECASE | re.DOTALL)
            if jm:
                justification = self.clean_justification(jm.group(1))
                break

        if not justification:
            sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 20]
            if sentences:
                justification = self.clean_justification(sentences[-1])

        return {
            "verdict": matched_verdict,
            "justification": justification,
            "confidence": 0.5,
        }
