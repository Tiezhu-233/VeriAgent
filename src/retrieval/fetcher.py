"""Fetch only public HTTP(S) pages. Pin a validated address for each hop including redirects."""

import asyncio
import ipaddress
import socket
import ssl
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit

from src.agent.budget import Stop
from src.agent.evidence import canonical_url


@dataclass
class FetchedContent:
    url: str
    title: str
    text: str
    meta_description: str = ""
    domain: str = ""
    success: bool = True
    error: str = ""
    paragraphs: list = field(default_factory=list)
    word_count: int = 0
    published_at: str | None = None
    date_source: str | None = None


def public_address(host, port):
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    for row in addresses:
        ip = ipaddress.ip_address(row[4][0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if not ip.is_global or ip.is_multicast:
            raise Stop("blocked_target")
    if not addresses:
        raise Stop("unreachable")
    return addresses[0][4][0]


class ContentFetcher:
    def __init__(self, config=None):
        self.cfg = config or {}
        self.workers = self.cfg.get("max_workers", 4)

    def get(self, url, timeout, allowed=lambda url: True, before_redirect=lambda: None):
        import urllib3

        end = time.monotonic() + min(self.cfg.get("timeout", 15), timeout)
        for hop in range(5):
            url = canonical_url(url)
            u = urlsplit(url)
            if not allowed(url) or u.port not in (None, 80, 443):
                raise Stop("blocked_target")
            if hop:
                before_redirect()
            host = u.hostname.encode("idna").decode()
            port = u.port or (443 if u.scheme == "https" else 80)
            address = public_address(host, port)
            if u.scheme == "https":
                pool = urllib3.HTTPSConnectionPool(
                    address,
                    port,
                    server_hostname=host,
                    assert_hostname=host,
                    cert_reqs=ssl.CERT_REQUIRED,
                )
            else:
                pool = urllib3.HTTPConnectionPool(address, port)
            try:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                headers = {
                    "Host": u.netloc,
                    "User-Agent": self.cfg.get("user_agent", "VeriAgent/2.0"),
                    "Accept-Encoding": "identity",
                }
                response = pool.urlopen(
                    "GET",
                    u.path + ("?" + u.query if u.query else ""),
                    headers=headers,
                    redirect=False,
                    retries=False,
                    timeout=remaining,
                    preload_content=False,
                )
                try:
                    if response.status in (301, 302, 303, 307, 308):
                        url = urljoin(url, response.headers["Location"])
                        continue
                    if response.status in (429, 500, 502, 503, 504):
                        raise Stop("temporary_error")
                    if response.status != 200:
                        raise Stop("unreadable_page")
                    mime = response.headers.get("Content-Type", "").split(";")[0].lower()
                    if mime not in ("text/html", "text/plain", "application/xhtml+xml"):
                        raise Stop("unsupported_type")
                    if response.headers.get("Content-Encoding", "identity") != "identity":
                        raise Stop("unsupported_encoding")
                    size = self.cfg.get("max_bytes", 2097152)
                    data = response.read(size + 1, decode_content=False)
                    if len(data) > size:
                        raise Stop("response_too_large")
                    if time.monotonic() > end:
                        raise TimeoutError()
                    return self._parse_html(url, data)
                finally:
                    response.close()
            except urllib3.exceptions.TimeoutError:
                raise TimeoutError() from None
            finally:
                pool.close()
        raise Stop("too_many_redirects")

    def _parse_html(self, url, html):
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for elem in soup.select("script, style, nav, footer, aside, form, noscript"):
            elem.decompose()
        meta = soup.select_one(
            'meta[property="article:published_time"],meta[itemprop="datePublished"]'
        )
        paragraphs = [p.get_text(" ", strip=True) for p in soup.select("p,li,h2,h3")]
        text = (
            "\n".join(p for p in paragraphs if len(p) >= self.cfg.get("min_paragraph_length", 20))
            if paragraphs
            else soup.get_text(" ", strip=True)
        )
        text = text[: self.cfg.get("max_content_length", 50000)]
        if not text.strip():
            raise Stop("empty_body")
        return FetchedContent(
            url,
            soup.title.get_text(strip=True) if soup.title else "",
            text,
            domain=urlsplit(url).hostname,
            paragraphs=text.splitlines(),
            word_count=len(text.split()),
            published_at=meta.get("content") if meta else None,
            date_source="metadata" if meta else None,
        )

    def fetch_url(self, url):
        try:
            return self.get(url, self.cfg.get("timeout", 15))
        except Exception as exc:
            code = (
                str(exc)
                if isinstance(exc, Stop)
                else "provider_timeout"
                if isinstance(exc, TimeoutError)
                else "fetch_error"
            )
            return FetchedContent(url, "", "", success=False, error=code)

    def fetch_urls(self, urls):
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self.fetch_url, urls))

    async def fetch_url_async(self, session, url):
        return await asyncio.to_thread(self.fetch_url, url)

    async def fetch_urls_async(self, urls):
        return await asyncio.to_thread(self.fetch_urls, urls)
