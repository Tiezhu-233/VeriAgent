import os
import json
import time
import logging
import re
from pathlib import Path
from typing import Dict, Any, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

from tqdm import tqdm
from openai import OpenAI

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # D:\pythonProject
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.config_loader import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o")
MAX_TOKENS = int(os.getenv("OPENAI_MAX_TOKENS", "512"))


# -----------------------
# 0) Find project root (data 和 src 平级)
# -----------------------
def find_project_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(20):
        if (p / "data").exists() and (p / "src").exists():
            return p
        p = p.parent
    raise RuntimeError("Cannot find project root containing both 'data' and 'src'.")


# -----------------------
# 1) OpenAI Client
# -----------------------
def build_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")  # 用兼容服务才需要
    if not api_key:
        logging.warning("⚠️ OPENAI_API_KEY not found in environment variables.")
    return OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)


# -----------------------
# 2) Utils
# -----------------------
def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def format_links(links) -> str:
    if links is None:
        return ""
    if isinstance(links, list):
        return ", ".join(map(str, links))
    return str(links)


def extract_domains(evidence_list: List[Dict[str, Any]]) -> List[str]:
    """
    从 evidence links 提取域名（去重保序），用于 prompt 约束 source_hint 和 site: 过滤。
    支持 links 为 str 或 list[str]。
    """
    domains: List[str] = []
    for e in (evidence_list or []):
        links = e.get("links")
        if not links:
            continue
        if isinstance(links, str):
            links = [links]
        for u in links:
            if not u or not isinstance(u, str):
                continue
            try:
                d = urlparse(u).netloc.lower()
                if d:
                    domains.append(d)
            except Exception:
                continue

    seen = set()
    uniq = []
    for d in domains:
        if d not in seen:
            uniq.append(d)
            seen.add(d)
    return uniq[:8]  # 避免 prompt 过长


def build_context_text(claim: str, evidence_list: List[Dict[str, Any]]) -> str:
    """
    用于 Step3 质检：把 claim + evidence sentence 拼成一个“允许出现的文本库”。
    """
    ev_sents = []
    for e in (evidence_list or []):
        s = e.get("sentence")
        if isinstance(s, str) and s.strip():
            ev_sents.append(s.strip())
    return (claim or "") + "\n" + "\n".join(ev_sents)


# -----------------------
# 3) Step3: 质检与重生成
# -----------------------
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")

def validate_output(
    out: Dict[str, Any],
    allow_domains: List[str],
    allowed_text: str
) -> Tuple[bool, str]:
    """
    启发式质量检查：
    - keys 完整
    - evidence 有 domains 时，keywords 至少包含一个 site:domain 或者 site:gov.uk 等（至少出现 site:）
    - 不应引入 claim+evidence 之外的年份（启发式：输出有年份但 allowed_text 没有该年份）
    - 不应引入明显的新专名（启发式：出现 "Firstname Lastname" 且 allowed_text 未出现）
    """
    required = {"keywords", "question", "source_hint"}
    if not isinstance(out, dict) or not required.issubset(set(out.keys())):
        return False, "missing_keys"

    keywords = str(out.get("keywords", "")).strip()
    question = str(out.get("question", "")).strip()
    source_hint = str(out.get("source_hint", "")).strip()
    if not keywords or not question or not source_hint:
        return False, "empty_fields"

    # 若 evidence 提供了 domains，则要求 keywords 至少含 site:
    if allow_domains:
        if "site:" not in keywords:
            return False, "no_site_filter"

    # 年份一致性：输出出现年份，但 allowed_text 中没有该年份 -> 判失败
    allowed_years = set(YEAR_RE.findall(allowed_text))  # 注意这里 findall 返回 ("19"/"20")，不够用
    # 改成找完整年份
    allowed_years_full = set(re.findall(r"\b(?:19|20)\d{2}\b", allowed_text))
    out_years_full = set(re.findall(r"\b(?:19|20)\d{2}\b", keywords + " " + question + " " + source_hint))
    extra_years = out_years_full - allowed_years_full
    if extra_years:
        return False, f"hallucinated_years:{sorted(extra_years)}"

    # 简单“人名样式”检测：两个首字母大写单词连在一起（例如 Theresa May）
    # 允许证据中出现的专名；若不在 allowed_text 则判风险
    name_like = re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", keywords + " " + question + " " + source_hint)
    # 过滤掉常见非人名短语（可按你数据再扩充）
    blacklist = {"United Kingdom", "England Wales", "Crown Prosecution", "Home Office", "Ministry of Justice", "Office for National", "National Crime", "House of Commons"}
    name_like = [n for n in name_like if n not in blacklist]
    for n in name_like:
        if n not in allowed_text:
            return False, f"hallucinated_name:{n}"

    return True, "ok"


def tighten_prompt(original_prompt: str) -> str:
    """
    第二次生成时使用更严格的提示词。
    """
    return original_prompt + """
STRICT MODE (must follow):
- Do NOT add any named people, organizations, report titles, or years unless they appear verbatim in the Claim or Gold Evidence sentences/links.
- If you are unsure about a specific year or person, OMIT it.
- keywords MUST be: "query1 | query2" (two queries separated by a pipe).
- If domains are provided, at least one query MUST include site:<one_of_domains>.
- source_hint MUST be derived from the provided domains (either the domain itself or its organization name).
"""


# -----------------------
# 4) Core: call model (Step1+2)
# -----------------------
def generate_pseudo_queries(
    client: OpenAI,
    claim: str,
    evidence_list: List[Dict[str, Any]],
    justification: str
) -> Dict[str, Any]:

    domains = extract_domains(evidence_list)
    domain_text = ", ".join(domains) if domains else "(none)"

    evidence_lines = []
    for e in (evidence_list or []):
        sent = (e.get("sentence") or "").strip()
        links = format_links(e.get("links"))
        evidence_lines.append(f"- {sent} (Links: {links})")
    evidence_text = "\n".join(evidence_lines) if evidence_lines else "- (no evidence provided)"

    # Step2: 硬约束
    prompt = f"""
You are an expert Fact-Checking Search Engineer.

Goal: Reverse-engineer Google search queries that would lead to the specific evidence below.

Input Claim:
"{claim}"

Gold Evidence (sentences + links):
{evidence_text}

Evidence link domains (use these for site: filters and for source_hint):
{domain_text}

Context (may be incomplete):
{(justification or "")[:300]}...

Hard constraints:
- Do NOT introduce any new named entities (people, organizations, report titles, years) that are not explicitly present in the Claim or Gold Evidence.
- If domains are provided, at least one keyword query MUST include site:<one_of_domains>.
- keywords MUST be a single string that contains TWO keyword-style queries separated by " | " (pipe).
- question MUST be a single natural language question.
- source_hint MUST be derived from the evidence link domains (either the domain itself or the mapped organization name).

Return JSON with keys exactly: ["keywords", "question", "source_hint"].
"""

    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=MAX_TOKENS,
                response_format={"type": "json_object"},
            )
            out = json.loads(resp.choices[0].message.content)

            # Step3: 质检失败则用更严格 prompt 重生成一次
            allowed_text = build_context_text(claim, evidence_list)
            ok, reason = validate_output(out, domains, allowed_text)
            if ok:
                return out

            logging.warning(f"⚠️ Validation failed ({reason}). Regenerating in STRICT MODE...")
            strict = tighten_prompt(prompt)
            resp2 = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": strict}],
                max_tokens=MAX_TOKENS,
                response_format={"type": "json_object"},
            )
            out2 = json.loads(resp2.choices[0].message.content)
            ok2, reason2 = validate_output(out2, domains, allowed_text)
            if ok2:
                return out2

            # 两次都不通过：返回第二次结果，但记录原因（你也可以选择 raise）
            logging.warning(f"⚠️ Still failed after STRICT MODE ({reason2}). Keeping output anyway.")
            return out2

        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise last_err


# -----------------------
# 5) Main
# -----------------------
def main():
    root = find_project_root(Path(__file__).parent)
    logging.info(f"CWD: {Path.cwd()}")
    logging.info(f"Project root: {root}")

    cfg = load_config()

    rel_in = cfg["paths"]["raw_dataset"]  # 或 processed_dataset
    in_path = (root / rel_in).resolve()
    out_path = (root / "query_gen_train.json").resolve()

    logging.info(f"Input:  {in_path} (exists={in_path.exists()})")
    logging.info(f"Output: {out_path}")

    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    client = build_client()

    processed_dataset = []
    fail_count = 0

    LIMIT = 50
    count = 0

    for entry in tqdm(read_jsonl(in_path), desc="Generating pseudo queries"):
        if count >= LIMIT:
            break

        claim_id = entry.get("claim_id", "UNKNOWN_ID")
        try:
            claim = entry.get("claim", "")
            evidence = entry.get("evidence", [])
            justification = entry.get("justification", "")

            target_output = generate_pseudo_queries(client, claim, evidence, justification)

            processed_dataset.append({
                "id": claim_id,
                "image": entry.get("image_data", []),
                "conversations": [
                    {
                        "from": "user",
                        "value": f"Claim: {claim}\n\nProvide search queries and potential sources to verify this claim."
                    },
                    {
                        "from": "assistant",
                        "value": json.dumps(target_output, ensure_ascii=False)
                    }
                ]
            })
            count += 1

        except Exception as e:
            fail_count += 1
            logging.error(f"Error processing {claim_id}: {e}")

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(processed_dataset, f, ensure_ascii=False, indent=2)

    logging.info(f"✅ Saved {len(processed_dataset)} samples to {out_path}. Failed: {fail_count}")


if __name__ == "__main__":
    main()
