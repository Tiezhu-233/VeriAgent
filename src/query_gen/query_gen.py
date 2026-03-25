
import os
import sys
import json
import time
import logging
import re
from pathlib import Path
from typing import Dict, Any, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

from tqdm import tqdm
from openai import OpenAI

# -----------------------
# Path: ensure src import works
# -----------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # e.g. D:\pythonProject
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.config_loader import load_config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o")
MAX_TOKENS = int(os.getenv("OPENAI_MAX_TOKENS", "512"))


# -----------------------
# 0) Find project root (data 和 src 平级)
# -----------------------
def find_project_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(25):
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
# 2) IO Utils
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


# -----------------------
# 3) Domain + validation helpers (Step1/2/3 강화)
# -----------------------
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
SITE_RE = re.compile(r"site:([^\s|]+)", re.IGNORECASE)

STOP = {
    "the", "a", "an", "of", "to", "in", "on", "and", "or", "for", "is", "are",
    "was", "were", "be", "been", "with", "by", "as", "at", "from", "that", "this",
    "it", "its", "their", "his", "her", "they", "them", "we", "you", "i"
}


def norm_domain(d: str) -> str:
    d = (d or "").strip().lower()
    if d.startswith("www."):
        d = d[4:]
    return d


def extract_domains(evidence_list: List[Dict[str, Any]]) -> List[str]:
    """
    从 evidence links 提取域名（去重保序），用于:
    - prompt 约束 site:
    - source_hint 由域名映射（后处理）
    """
    domains: List[str] = []
    for e in (evidence_list or []):
        links = e.get("links")
        if not links:
            continue

        if isinstance(links, str):
            links = [links]

        if not isinstance(links, list):
            continue

        for u in links:
            if not u or not isinstance(u, str):
                continue
            try:
                netloc = urlparse(u).netloc
                d = norm_domain(netloc)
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

    return uniq[:8]  # 控制 prompt 长度


def build_allowed_text(claim: str, evidence_list: List[Dict[str, Any]]) -> str:
    ev_sents = []
    for e in (evidence_list or []):
        s = e.get("sentence")
        if isinstance(s, str) and s.strip():
            ev_sents.append(s.strip())
    return (claim or "") + "\n" + "\n".join(ev_sents)


def extract_site_filters(keywords: str) -> List[str]:
    return [norm_domain(m.group(1)) for m in SITE_RE.finditer(keywords or "")]


def site_matches(site: str, allow: str) -> bool:
    """
    允许父/子域匹配：
    - site == allow
    - site endswith .allow
    - allow endswith .site
    例：allow=assets.publishing.service.gov.uk, site=gov.uk => allow endswith .gov.uk ✅
    """
    site = norm_domain(site)
    allow = norm_domain(allow)
    return site == allow or site.endswith("." + allow) or allow.endswith("." + site)


def tokens(s: str) -> set:
    ws = re.findall(r"[A-Za-z0-9]+", (s or "").lower())
    return {w for w in ws if w not in STOP and len(w) >= 3}


def validate_query_overlap(claim: str, keywords: str) -> bool:
    """
    防止 query 语义漂移：每个 query 至少与 claim 有一个 token 重叠（启发式）。
    """
    t_claim = tokens(claim)
    parts = [p.strip() for p in (keywords or "").split("|") if p.strip()]
    if len(parts) < 2:
        return False
    for q in parts[:2]:
        if not (tokens(q) & t_claim):
            return False
    return True


# 域名->统一 source_hint 映射
DOMAIN_HINT = {
    "ons.gov.uk": "ONS",
    "bbc.co.uk": "BBC",
    "gov.uk": "UK Government",
    "assets.publishing.service.gov.uk": "UK Government",
    "publishing.service.gov.uk": "UK Government",
    "parliament.uk": "UK Parliament",
    "cps.gov.uk": "CPS",
    "legislation.gov.uk": "UK Legislation",
    "nationalcrimeagency.gov.uk": "National Crime Agency",
    "sentencingcouncil.judiciary.gov.uk": "Sentencing Council",
    "judiciary.uk": "UK Judiciary",
    "judiciary.gov.uk": "UK Judiciary",
    "london.gov.uk": "Greater London Authority",
    "fullfact.org": "Full Fact",
    "policeconduct.gov.uk": "IOPC",
    "homeoffice.gov.uk": "Home Office",
    "justice.gov.uk": "Ministry of Justice",
}


def pick_source_hint(domains: List[str]) -> str:
    """
    优先选择“最具体”的域名匹配（长度更长更具体）。
    1) 直接命中 DOMAIN_HINT
    2) 命中父域（例如 assets.publishing.service.gov.uk -> gov.uk）
    3) fallback: 返回第一个域名
    """
    if not domains:
        return "unknown"

    nd = [norm_domain(d) for d in domains if d]
    if not nd:
        return "unknown"

    # 先按长度降序，优先更具体域名
    nd_sorted = sorted(nd, key=len, reverse=True)

    for d in nd_sorted:
        if d in DOMAIN_HINT:
            return DOMAIN_HINT[d]

    # 尝试父域匹配
    for d in nd_sorted:
        parts = d.split(".")
        for i in range(1, len(parts) - 1):
            parent = ".".join(parts[i:])
            if parent in DOMAIN_HINT:
                return DOMAIN_HINT[parent]

    return nd_sorted[0]


def validate_output(
    out: Dict[str, Any],
    claim: str,
    allow_domains: List[str],
    allowed_text: str
) -> Tuple[bool, str]:
    required = {"keywords", "question", "source_hint"}
    if not isinstance(out, dict) or not required.issubset(set(out.keys())):
        return False, "missing_keys"

    keywords = str(out.get("keywords", "")).strip()
    question = str(out.get("question", "")).strip()
    source_hint = str(out.get("source_hint", "")).strip()

    if not keywords or not question:
        return False, "empty_keywords_or_question"

    # 必须是两个 query 的 "q1 | q2"
    parts = [p.strip() for p in keywords.split("|") if p.strip()]
    if len(parts) < 2:
        return False, "keywords_not_two_queries"

    # 若 evidence 有域名：site: 必须出现，且 site 域名必须来自 evidence domains（允许父/子域）
    sites = extract_site_filters(keywords)
    if allow_domains:
        if not sites:
            return False, "no_site_filter"
        bad_sites = [s for s in sites if not any(site_matches(s, a) for a in allow_domains)]
        if bad_sites:
            return False, f"site_not_in_evidence:{bad_sites}"
    else:
        # 没 evidence 域名时，最好不要硬塞 site:（避免凭空编域名）
        if sites:
            return False, "site_filter_without_evidence"

    # 防漂移：每个 query 与 claim token 至少有重叠
    if not validate_query_overlap(claim, keywords):
        return False, "query_not_overlapping_claim"

    # 年份一致性：输出出现年份，但 claim+evidence 不包含该年份 => 判失败
    allowed_years_full = set(YEAR_RE.findall(allowed_text))
    out_years_full = set(YEAR_RE.findall(keywords + " " + question + " " + source_hint))
    extra_years = out_years_full - allowed_years_full
    if extra_years:
        return False, f"hallucinated_years:{sorted(extra_years)}"

    # 简单“人名样式”检测：两个首字母大写单词连在一起（启发式）
    # 若不在 claim/evidence 文本中出现，则视为风险
    # （避免模型无端引入某某人名）
    name_like = re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", keywords + " " + question + " " + source_hint)

    # 常见机构短语白名单（按需要扩充）
    whitelist = {
        "United Kingdom", "England Wales", "Home Office", "Ministry Justice",
        "Office National", "National Crime", "Crown Prosecution", "Greater London",
        "UK Parliament", "UK Government"
    }
    for n in name_like:
        if n in whitelist:
            continue
        if n not in allowed_text:
            return False, f"hallucinated_name:{n}"

    # source_hint 不允许空（我们会后处理，但这里也抓一下）
    if not source_hint:
        return False, "empty_source_hint"

    return True, "ok"


def tighten_prompt(original_prompt: str) -> str:
    return original_prompt + """
STRICT MODE (must follow):
- Do NOT add any named people, organizations, report titles, or years unless they appear verbatim in the Claim or Gold Evidence sentences/links.
- If unsure, OMIT specifics (especially years and names).
- keywords MUST be: "query1 | query2" (two queries separated by a pipe).
- If domains are provided, at least one query MUST include site:<one_of_domains>, and you MUST NOT use any other site: domain.
- source_hint MUST be derived from the provided domains ONLY.
"""


# -----------------------
# 4) Core: call model (Step1+2) + validate/regenerate (Step3)
# -----------------------
def generate_pseudo_queries(
    client: OpenAI,
    claim: str,
    evidence_list: List[Dict[str, Any]],
    justification: str
) -> Dict[str, Any]:
    claim = claim or ""
    evidence_list = evidence_list or []
    justification = justification or ""

    domains = extract_domains(evidence_list)
    domain_text = ", ".join(domains) if domains else "(none)"

    evidence_lines = []
    for e in evidence_list:
        sent = (e.get("sentence") or "").strip()
        links = format_links(e.get("links"))
        evidence_lines.append(f"- {sent} (Links: {links})")
    evidence_text = "\n".join(evidence_lines) if evidence_lines else "- (no evidence provided)"

    prompt = f"""
You are an expert Fact-Checking Search Engineer.

Goal: Reverse-engineer Google search queries that would lead to the specific evidence below.

Input Claim:
"{claim}"

Gold Evidence (sentences + links):
{evidence_text}

Evidence link domains (use ONLY these for site: filters and for source_hint):
{domain_text}

Context (may be incomplete):
{justification[:250]}...

Hard constraints:
- Do NOT introduce any new named entities (people, organizations, report titles, years) that are not explicitly present in the Claim or Gold Evidence.
- keywords MUST be exactly TWO keyword-style queries separated by " | " (pipe).
- If domains are provided (not "(none)"):
  - At least one of the two queries MUST include site:<one_of_domains>.
  - Do NOT use site: with any domain outside the provided domain list.
- If domains are not provided:
  - Do NOT use any site: filter.
- question MUST be a single natural language question.
- source_hint MUST be derived ONLY from the evidence domains (either the domain itself or its organization name).

Return JSON with keys exactly: ["keywords", "question", "source_hint"].
"""

    allowed_text = build_allowed_text(claim, evidence_list)

    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            # 1st try
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=MAX_TOKENS,
                response_format={"type": "json_object"},
            )
            out = json.loads(resp.choices[0].message.content)

            # 后处理：source_hint 统一、非空
            out["source_hint"] = pick_source_hint(domains)

            ok, reason = validate_output(out, claim, domains, allowed_text)
            if ok:
                return out

            logging.warning(f"⚠️ Validation failed ({reason}). Regenerating in STRICT MODE...")

            # strict try
            strict_prompt = tighten_prompt(prompt)
            resp2 = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": strict_prompt}],
                max_tokens=MAX_TOKENS,
                response_format={"type": "json_object"},
            )
            out2 = json.loads(resp2.choices[0].message.content)
            out2["source_hint"] = pick_source_hint(domains)

            ok2, reason2 = validate_output(out2, claim, domains, allowed_text)
            if ok2:
                return out2

            logging.warning(f"⚠️ Still failed after STRICT MODE ({reason2}). Keeping STRICT output.")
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

    # 输入 jsonl：你需要确认这里用 raw_dataset 还是 processed_dataset
    rel_in = cfg["paths"]["raw_dataset"]
    in_path = (root / rel_in).resolve()
    out_path = (root / "query_gen_train.json").resolve()

    logging.info(f"Input:  {in_path} (exists={in_path.exists()})")
    logging.info(f"Output: {out_path}")

    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    client = build_client()

    processed_dataset: List[Dict[str, Any]] = []
    fail_count = 0

    LIMIT = int(os.getenv("QUERYGEN_LIMIT", "1000"))  # 测试：环境变量可覆盖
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

    logging.info(f" Saved {len(processed_dataset)} samples to {out_path}. Failed: {fail_count}")


if __name__ == "__main__":
    main()
