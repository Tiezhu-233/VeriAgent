from difflib import SequenceMatcher
from urllib.parse import urlsplit

from src.agent.evidence import canonical_url, date_allowed, normalize


def rejection(cfg, url, as_of=None, published=None, body=None):
    try:
        url = canonical_url(url)
    except (ValueError, TypeError):
        return "invalid_url"
    if cfg["backend"] != "given":
        hostname = urlsplit(url).hostname.rstrip(".")
        if any(hostname == d or hostname.endswith("." + d) for d in cfg["exclude_domains"]):
            return "annotation_source"
        if url in {canonical_url(x) for x in cfg["exclude_urls"]}:
            return "annotation_source"
        if body and any(
            SequenceMatcher(None, normalize(body).lower(), normalize(x).lower()).ratio() >= 0.9
            for x in cfg["exclude_texts"]
        ):
            return "near_duplicate"
    if (body is not None or published) and not date_allowed(published, as_of, cfg["require_date"]):
        return "date_unavailable"
    return None
