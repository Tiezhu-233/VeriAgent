"""One transport request per engine attempt. Retry, fan-out and quotas belong to the scheduler."""

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from src.agent.budget import Stop
from src.data.manifest import fingerprint


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str
    rank: int


def request_engine(name, cfg, query, n, timeout):
    import requests

    params = {"q": query}
    headers = {}
    payload = None
    if name == "tavily":
        url = "https://api.tavily.com/search"
        headers = {"Authorization": "Bearer " + cfg["api_key"]}
        payload = {
            "query": query,
            "max_results": n,
            "search_depth": cfg.get("search_depth", "basic"),
            "topic": cfg.get("topic", "general"),
        }
        params = {}
        timeout = min(timeout, cfg.get("timeout", 30))
    elif name == "google":
        url = "https://www.googleapis.com/customsearch/v1"
        params.update(key=cfg["api_key"], cx=cfg["cx"], num=n)
    elif name == "bing":
        url = "https://api.bing.microsoft.com/v7.0/search"
        headers = {"Ocp-Apim-Subscription-Key": cfg["api_key"]}
        params.update(count=n)
    elif name == "serpapi":
        url = "https://serpapi.com/search.json"
        params.update(api_key=cfg["api_key"], engine=cfg.get("engine", "google"), num=n)
    elif name == "duckduckgo":
        url = "https://html.duckduckgo.com/html/"
    else:
        raise Stop("unknown_engine")
    try:
        with requests.request(
            "POST" if payload else "GET",
            url,
            params=params,
            json=payload,
            headers=headers,
            timeout=timeout,
            allow_redirects=False,
        ) as response:
            if response.status_code in (408, 429, 500, 502, 503, 504):
                raise Stop("temporary_error")
            if response.status_code != 200:
                raise Stop("provider_error")
            if name == "duckduckgo":
                from bs4 import BeautifulSoup

                soup = BeautifulSoup(response.content, "html.parser")
                rows = []
                for block in soup.select(".result"):
                    a = block.select_one(".result__a")
                    if not a:
                        continue
                    link = a.get("href", "")
                    link = parse_qs(urlsplit(link).query).get("uddg", [link])[0]
                    rows.append(
                        {
                            "title": a.get_text(strip=True),
                            "url": link,
                            "snippet": block.get_text(" ", strip=True),
                        }
                    )
                if not rows and not soup.select_one(".no-results"):
                    raise Stop("invalid_response")
            else:
                body = response.json()
                if body.get("error"):
                    raise Stop("provider_error")
                rows = body.get(
                    "results",
                    body.get(
                        "items",
                        body.get("organic_results", body.get("webPages", {}).get("value", [])),
                    ),
                )
    except requests.Timeout:
        raise TimeoutError() from None
    except requests.RequestException:
        raise Stop("temporary_error") from None
    return [
        SearchResult(
            item.get("title") or item.get("name", ""),
            item.get("url") or item.get("link", ""),
            item.get("snippet") or item.get("content", ""),
            name,
            i + 1,
        )
        for i, item in enumerate(rows[:n])
    ]


class MockSearchClient:
    def __init__(self, cache_dir="./data/search_cache", namespace="default"):
        self.directory = Path(cache_dir)
        self.namespace = namespace

    def _cache_path(self, query):
        return self.directory / (fingerprint([self.namespace, query]) + ".json")

    def search(self, query, num_results=10):
        path = self._cache_path(query)
        if not path.is_file():
            raise Stop("replay_miss")
        return [
            SearchResult(**r) for r in json.loads(path.read_text(encoding="utf8"))[:num_results]
        ]

    def save_to_cache(self, query, results):
        self.directory.mkdir(exist_ok=True, parents=True)
        self._cache_path(query).write_text(json.dumps([vars(r) for r in results]), encoding="utf8")


class SearchClient:
    def __init__(self, config):
        self.config = config

    def engines(self):
        return {
            name: (lambda q, n, t, k=name: request_engine(k, self.config.get(k, {}), q, n, t))
            for name in self.config.get("engines", ["duckduckgo"])
        }

    def search(self, query, num_results=10):
        from src.agent.state import RunState
        from src.data.records import ClaimInput
        from src.utils.config_loader import load_settings

        from .service import search_engines

        state = RunState(
            ClaimInput("single", query), load_settings(overrides={"search": self.config})
        )
        rows = search_engines(state, self.engines(), query, num_results)
        if not state.successful_checks:
            raise Stop(state.last_error or "provider_error")
        return [SearchResult(**row) for row in rows]


class DuckDuckGoClient:
    def search(self, query, num_results=10):
        return request_engine("duckduckgo", {}, query, num_results, 20)
