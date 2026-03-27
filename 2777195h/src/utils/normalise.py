from __future__ import annotations

import re
import unicodedata

ARXIV_ID_RE = re.compile(r"\b((?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?)\b", re.IGNORECASE)
DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", re.IGNORECASE)


def strip_latex(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\$[^$]*\$", " ", text)
    for _ in range(3):
        text = re.sub(r"\\[a-zA-Z]+\*?\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    text = text.replace("{", " ").replace("}", " ")
    return text


def normalize_text(text: str | None) -> str:
    if not text:
        return ""
    text = strip_latex(text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_title(title: str | None) -> str:
    return normalize_text(title)


def normalize_author_name(name: str | None) -> str:
    if not name:
        return ""
    name = unicodedata.normalize("NFKD", name)
    name = "".join(ch for ch in name if not unicodedata.combining(ch))
    name = name.lower().strip()
    name = re.sub(r"\bdr\.?\b|\bprof\.?\b", " ", name)
    name = re.sub(r"[^a-z\s,\-']", " ", name)
    name = re.sub(r"\s+", " ", name).strip(" ,")
    return name


def extract_family_name(name: str | None) -> str:
    n = normalize_author_name(name)
    if not n:
        return ""
    if "," in n:
        return n.split(",", 1)[0].strip()
    parts = n.split()
    return parts[-1] if parts else ""


def normalize_arxiv_id(raw: str | None) -> str | None:
    if not raw:
        return None
    raw = raw.strip()
    if raw.lower().startswith("arxiv:"):
        raw = raw.split(":", 1)[1].strip()
    m = ARXIV_ID_RE.search(raw)
    if not m:
        return None
    return m.group(1)


def split_arxiv_version(arxiv_id: str | None) -> tuple[str | None, int | None]:
    if not arxiv_id:
        return None, None
    aid = normalize_arxiv_id(arxiv_id)
    if not aid:
        return None, None
    m = re.match(r"^(.*?)(?:v(\d+))?$", aid, re.IGNORECASE)
    if not m:
        return aid, 1
    base = m.group(1)
    ver = int(m.group(2)) if m.group(2) else 1
    return base, ver


def normalize_doi(raw: str | None) -> str | None:
    if not raw:
        return None
    m = DOI_RE.search(raw)
    return m.group(0).lower() if m else None


def extract_year(text: str | None) -> int | None:
    if not text:
        return None
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", text)
    if not years:
        return None
    # Prefer the first plausible year in citation strings.
    return int(years[0])
