from __future__ import annotations

import json
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable

from normalise import normalize_arxiv_id
from schemas import ParsedCitation


class ExternalSourceError(RuntimeError):
    pass


@dataclass(slots=True)
class ExternalArxivHint:
    source: str
    arxiv_id: str
    title: str | None = None
    year: int | None = None


class _RateLimiter:
    def __init__(self, delay_seconds: float) -> None:
        self.delay_seconds = max(0.0, delay_seconds)
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last
            if elapsed < self.delay_seconds:
                time.sleep(self.delay_seconds - elapsed)
            self._last = time.monotonic()


class _HttpJsonClient:
    def __init__(
        self,
        base_url: str,
        user_agent: str,
        rate_limit_seconds: float,
        run_logger: Callable[[str], None] | None = None,
    ) -> None:
        self.base_url = base_url
        self.user_agent = user_agent
        self.rate_limiter = _RateLimiter(rate_limit_seconds)
        self.run_logger = run_logger

    def _log(self, message: str) -> None:
        if self.run_logger:
            self.run_logger(message)

    def get_json(self, params: dict[str, str | int], headers: dict[str, str] | None = None) -> dict:
        query = urllib.parse.urlencode(params)
        url = f"{self.base_url}?{query}"
        req_headers = {"User-Agent": self.user_agent}
        if headers:
            req_headers.update(headers)

        self.rate_limiter.wait()
        self._log(f"http_get_external {url}")

        request = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                payload = response.read().decode("utf-8")
        except Exception as exc:
            raise ExternalSourceError(f"External API request failed: {exc}") from exc

        try:
            return json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ExternalSourceError(f"Invalid JSON from external API: {exc}") from exc


class OpenAlexHintClient:
    def __init__(
        self,
        base_url: str,
        user_agent: str,
        rate_limit_seconds: float = 1.0,
        api_key: str | None = None,
        mailto: str | None = None,
        run_logger: Callable[[str], None] | None = None,
    ) -> None:
        self.http = _HttpJsonClient(
            base_url=base_url,
            user_agent=user_agent,
            rate_limit_seconds=rate_limit_seconds,
            run_logger=run_logger,
        )
        self.api_key = api_key
        self.mailto = mailto

    def search_arxiv_hints(self, citation: ParsedCitation, limit: int = 5) -> list[ExternalArxivHint]:
        title = (citation.title or "").strip()
        if len(title) < 5:
            return []

        params: dict[str, str | int] = {
            "search": title[:300],
            "per_page": min(max(1, limit), 25),
            "select": "id,title,display_name,publication_year,ids",
        }
        if self.api_key:
            params["api_key"] = self.api_key
        if self.mailto:
            params["mailto"] = self.mailto

        try:
            data = self.http.get_json(params)
        except ExternalSourceError:
            return []

        hints: list[ExternalArxivHint] = []
        for item in data.get("results", []) or []:
            ids = item.get("ids") or {}
            arxiv_raw = ids.get("arxiv")
            arxiv_id = normalize_arxiv_id(arxiv_raw)
            if not arxiv_id:
                continue
            year = item.get("publication_year")
            hints.append(
                ExternalArxivHint(
                    source="openalex",
                    arxiv_id=arxiv_id,
                    title=item.get("title") or item.get("display_name"),
                    year=year if isinstance(year, int) else None,
                )
            )

        return hints


class SemanticScholarHintClient:
    def __init__(
        self,
        base_url: str,
        user_agent: str,
        rate_limit_seconds: float = 2.0,
        api_key: str | None = None,
        run_logger: Callable[[str], None] | None = None,
    ) -> None:
        self.http = _HttpJsonClient(
            base_url=base_url,
            user_agent=user_agent,
            rate_limit_seconds=rate_limit_seconds,
            run_logger=run_logger,
        )
        self.api_key = api_key

    def search_arxiv_hints(self, citation: ParsedCitation, limit: int = 5) -> list[ExternalArxivHint]:
        title = (citation.title or "").strip()
        if len(title) < 5:
            return []

        params: dict[str, str | int] = {
            "query": title[:300],
            "limit": min(max(1, limit), 20),
            "fields": "paperId,title,year,externalIds",
        }

        headers: dict[str, str] = {}
        if self.api_key:
            headers["x-api-key"] = self.api_key

        try:
            data = self.http.get_json(params, headers=headers)
        except ExternalSourceError:
            return []

        hints: list[ExternalArxivHint] = []
        for item in data.get("data", []) or []:
            ext = item.get("externalIds") or {}
            arxiv_raw = ext.get("ArXiv") or ext.get("ARXIV") or ext.get("arxiv")
            arxiv_id = normalize_arxiv_id(arxiv_raw)
            if not arxiv_id:
                continue
            year = item.get("year")
            hints.append(
                ExternalArxivHint(
                    source="s2",
                    arxiv_id=arxiv_id,
                    title=item.get("title"),
                    year=year if isinstance(year, int) else None,
                )
            )

        return hints
