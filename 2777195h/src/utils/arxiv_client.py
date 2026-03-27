from __future__ import annotations

import hashlib
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from normalise import split_arxiv_version
from schemas import Paper, PaperAuthor, PaperLinks


class ArxivClientError(RuntimeError):
    pass


class ArxivClient:
    """arXiv API client with global rate limiting and on-disk response cache."""

    _lock = threading.Lock()
    _last_request_monotonic = 0.0

    def __init__(
        self,
        base_url: str,
        user_agent: str,
        rate_limit_seconds: float,
        cache_dir: str | Path,
        run_logger=None,
        max_retries: int = 6,
        retry_backoff_seconds: float = 2.0,
    ) -> None:
        self.base_url = base_url.rstrip("?")
        self.user_agent = user_agent
        self.rate_limit_seconds = max(0.0, rate_limit_seconds)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.run_logger = run_logger
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))

    def _log(self, message: str) -> None:
        if self.run_logger:
            self.run_logger(message)

    def _respect_rate_limit(self) -> None:
        with ArxivClient._lock:
            now = time.monotonic()
            elapsed = now - ArxivClient._last_request_monotonic
            if elapsed < self.rate_limit_seconds:
                time.sleep(self.rate_limit_seconds - elapsed)
            ArxivClient._last_request_monotonic = time.monotonic()

    def _fetch(self, url: str) -> str:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        cache_file = self.cache_dir / f"{digest}.xml"
        meta_file = self.cache_dir / f"{digest}.json"

        if cache_file.exists():
            self._log(f"cache_hit {digest}")
            return cache_file.read_text(encoding="utf-8")

        request = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        self._log(f"http_get {url}")

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._respect_rate_limit()
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    payload = response.read().decode("utf-8")
                if not payload.strip():
                    raise ArxivClientError("empty arXiv response payload")
                break
            except urllib.error.HTTPError as exc:
                last_exc = exc
                # Retry transient server/load/rate-limit errors.
                if exc.code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    retry_after_header = (exc.headers or {}).get("Retry-After")
                    retry_after = 0.0
                    if retry_after_header and str(retry_after_header).isdigit():
                        retry_after = float(retry_after_header)
                    backoff = min(self.retry_backoff_seconds * (2 ** (attempt - 1)), 60.0)
                    wait_seconds = max(backoff, retry_after)
                    self._log(
                        f"http_retry attempt={attempt} code={exc.code} wait={wait_seconds:.1f}s url={url}"
                    )
                    time.sleep(wait_seconds)
                    continue
                raise ArxivClientError(f"arXiv API request failed: {exc}") from exc
            except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    wait_seconds = min(self.retry_backoff_seconds * (2 ** (attempt - 1)), 60.0)
                    self._log(
                        f"http_retry attempt={attempt} code=network wait={wait_seconds:.1f}s url={url}"
                    )
                    time.sleep(wait_seconds)
                    continue
                raise ArxivClientError(f"arXiv API request failed: {exc}") from exc
            except Exception as exc:
                last_exc = exc
                raise ArxivClientError(f"arXiv API request failed: {exc}") from exc
        else:
            raise ArxivClientError(f"arXiv API request failed after retries: {last_exc}")

        cache_file.write_text(payload, encoding="utf-8")
        meta_file.write_text(
            json.dumps(
                {
                    "url": url,
                    "fetched_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return payload

    def query_arxiv(
        self,
        search_query: str,
        start: int,
        max_results: int,
        sortBy: str,
        sortOrder: str,
    ) -> list[Paper]:
        params: dict[str, str | int] = {
            "start": max(0, int(start)),
            "max_results": max(1, int(max_results)),
            "sortBy": sortBy,
            "sortOrder": sortOrder,
        }

        search_query = (search_query or "").strip()
        if search_query.lower().startswith("id_list:"):
            params["id_list"] = search_query.split(":", 1)[1].strip()
        else:
            params["search_query"] = search_query

        encoded = urllib.parse.urlencode(params)
        url = f"{self.base_url}?{encoded}"
        payload = self._fetch(url)
        return self._parse_feed(payload)

    def _parse_feed(self, atom_xml: str) -> list[Paper]:
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }
        try:
            root = ET.fromstring(atom_xml)
        except ET.ParseError as exc:
            raise ArxivClientError(f"Cannot parse arXiv Atom payload: {exc}") from exc

        papers: list[Paper] = []
        for entry in root.findall("atom:entry", ns):
            atom_id = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
            abs_link = atom_id
            id_fragment = atom_id.rstrip("/").split("/")[-1]
            arxiv_id, version = split_arxiv_version(id_fragment)
            if not arxiv_id:
                continue
            paper_key = f"{arxiv_id}v{version or 1}"

            title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
            summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns) or "").split())

            authors: list[PaperAuthor] = []
            for author in entry.findall("atom:author", ns):
                name = (author.findtext("atom:name", default="", namespaces=ns) or "").strip()
                if not name:
                    continue
                parts = name.split()
                family = parts[-1] if parts else None
                given = " ".join(parts[:-1]) if len(parts) > 1 else None
                authors.append(PaperAuthor(name=name, given=given, family=family))

            published = self._to_utc_iso(entry.findtext("atom:published", default="", namespaces=ns))
            updated = self._to_utc_iso(entry.findtext("atom:updated", default="", namespaces=ns))

            categories = [
                c.attrib.get("term", "")
                for c in entry.findall("atom:category", ns)
                if c.attrib.get("term")
            ]
            primary_category_node = entry.find("arxiv:primary_category", ns)
            primary_category = primary_category_node.attrib.get("term") if primary_category_node is not None else None

            comment = self._safe_text(entry.findtext("arxiv:comment", default=None, namespaces=ns))
            journal_ref = self._safe_text(entry.findtext("arxiv:journal_ref", default=None, namespaces=ns))
            doi = self._safe_text(entry.findtext("arxiv:doi", default=None, namespaces=ns))

            pdf_link = None
            source_link = None
            for link in entry.findall("atom:link", ns):
                href = link.attrib.get("href")
                title_attr = (link.attrib.get("title") or "").lower()
                type_attr = (link.attrib.get("type") or "").lower()
                if not href:
                    continue
                if title_attr == "pdf" or type_attr == "application/pdf" or href.endswith(".pdf"):
                    pdf_link = href
                if "format=other" in href or "source" in href:
                    source_link = href

            atom_raw = ET.tostring(entry, encoding="unicode")

            papers.append(
                Paper(
                    paper_key=paper_key,
                    arxiv_id=arxiv_id,
                    version=version or 1,
                    title=title,
                    abstract=summary,
                    authors=authors,
                    published_utc=published,
                    updated_utc=updated,
                    primary_category=primary_category,
                    categories=categories,
                    comment=comment,
                    journal_ref=journal_ref,
                    doi=doi,
                    links=PaperLinks(abs=abs_link, pdf=pdf_link, source=source_link),
                    arxiv_atom_raw=atom_raw,
                )
            )

        return papers

    @staticmethod
    def _safe_text(value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped if stripped else None

    @staticmethod
    def _to_utc_iso(value: str | None) -> str:
        if not value:
            return ""
        raw = value.strip()
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return raw
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
        return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def paper_to_json_dict(paper: Paper) -> dict:
    data = asdict(paper)
    if data.get("links") is None:
        data["links"] = {"abs": "", "pdf": None, "source": None}
    return data
