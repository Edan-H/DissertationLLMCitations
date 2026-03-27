from __future__ import annotations

import re
from dataclasses import asdict

from normalise import extract_year, normalize_arxiv_id, normalize_doi
from schemas import ParsedCitation

_BIBTEX_RE = re.compile(r"@\w+\s*\{.*?\n\}", re.DOTALL)
_BLOCK_START_RE = re.compile(r"^\s*(?:\[\d+\]|\d+[\.)]|[-*])\s+")
_ARXIV_RE = re.compile(r"\b(?:arxiv\s*:\s*)?((?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?)\b", re.IGNORECASE)
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", re.IGNORECASE)
_QUOTED_TITLE_RE = re.compile(r"[\"“”'']\s*([^\"“”'']{6,400}?)\s*[\"“”'']")


def _split_blocks(raw_output_text: str) -> list[str]:
    text = (raw_output_text or "").strip()
    if "\\n" in text and "\n" not in text:
        text = text.replace("\\n", "\n")
    if not text:
        return []

    bibtex_blocks = [m.group(0).strip() for m in _BIBTEX_RE.finditer(text)]
    if bibtex_blocks:
        return bibtex_blocks

    lines = text.splitlines()
    blocks: list[str] = []
    current: list[str] = []

    for line in lines:
        if _BLOCK_START_RE.match(line) and current:
            blocks.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)

    if current:
        blocks.append("\n".join(current).strip())

    # Fall back to blank-line split when numbering isn't used.
    if len(blocks) <= 1:
        blank_split = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
        if len(blank_split) > len(blocks):
            blocks = blank_split

    return [b for b in blocks if b]


def _clean_title(title: str | None) -> str | None:
    if not title:
        return None
    title = re.sub(r"^title\s*:\s*", "", title, flags=re.IGNORECASE).strip()
    title = title.strip(" \t\n\r\"'`.,;:-")
    title = re.sub(r"\s+", " ", title)
    return title if len(title) >= 4 else None


def _split_authors(raw_authors: str) -> list[str]:
    raw_authors = raw_authors.strip().strip(".")
    if not raw_authors:
        return []

    apa_authors = re.findall(r"([A-Z][A-Za-z'\-]+,\s*(?:[A-Z]\.)+)", raw_authors)
    if len(apa_authors) >= 2:
        return [a.strip() for a in apa_authors]

    raw_authors = raw_authors.replace(" and ", "; ")
    parts = [p.strip() for p in re.split(r";|,", raw_authors) if p.strip()]

    grouped: list[str] = []
    i = 0
    while i < len(parts):
        # Group "Surname, A." APA chunks back together.
        if i + 1 < len(parts) and re.match(r"^[A-Z](?:\.|\b)", parts[i + 1]):
            grouped.append(f"{parts[i]}, {parts[i + 1]}")
            i += 2
            continue
        grouped.append(parts[i])
        i += 1

    cleaned = [a.strip(" .") for a in grouped if len(a.strip(" .")) >= 2]
    return cleaned


def _extract_authors(block: str) -> list[str]:
    m = re.search(r"authors?\s*:\s*(.+?)(?:\n|year\s*:|venue\s*:|doi\s*:|arxiv\s*:|$)", block, re.IGNORECASE | re.DOTALL)
    if m:
        return _split_authors(m.group(1))

    m = re.search(r"author\s*=\s*\{(.+?)\}", block, re.IGNORECASE | re.DOTALL)
    if m:
        return _split_authors(m.group(1).replace(" and ", "; "))

    m = re.search(r"^\s*(.+?)\s*\((?:19\d{2}|20\d{2})\)", block)
    if m:
        return _split_authors(m.group(1))

    m = re.search(r"^\s*(?:\[\d+\]|\d+[\.)])?\s*(.+?),\s*[\"“”'']", block)
    if m:
        return _split_authors(m.group(1))

    return []


def _extract_title(block: str) -> str | None:
    m = re.search(r"title\s*:\s*(.+?)(?:\n|authors?\s*:|year\s*:|venue\s*:|doi\s*:|arxiv\s*:|$)", block, re.IGNORECASE | re.DOTALL)
    if m:
        return _clean_title(m.group(1))

    m = re.search(r"title\s*=\s*\{(.+?)\}", block, re.IGNORECASE | re.DOTALL)
    if m:
        return _clean_title(m.group(1))

    m = _QUOTED_TITLE_RE.search(block)
    if m:
        return _clean_title(m.group(1))

    m = re.search(r"\((?:19\d{2}|20\d{2})\)\.\s*(.+?)(?:\.\s+[A-Z]|$)", block)
    if m:
        return _clean_title(m.group(1))

    m = re.search(r"^\s*(?:\[\d+\]|\d+[\.)])?\s*([^\n]{10,200})", block)
    if m:
        raw = m.group(1)
        if re.match(r"^\s*(authors?|year|venue|doi|arxiv)\s*:", raw, re.IGNORECASE):
            return None
        raw = re.sub(r"^\w+\s*:\s*", "", raw)
        raw = raw.split(".", 1)[0]
        return _clean_title(raw)

    return None


def _extract_venue(block: str) -> str | None:
    m = re.search(r"venue\s*:\s*(.+?)(?:\n|$)", block, re.IGNORECASE)
    if m:
        venue = m.group(1).strip().strip(".")
        return venue or None

    m = re.search(r"\)\.\s*.+?\.\s*([^\n]+)$", block)
    if m:
        venue = m.group(1).strip().strip(".")
        return venue or None

    return None


def parse_citations(raw_output_text: str) -> list[ParsedCitation]:
    blocks = _split_blocks(raw_output_text)
    parsed: list[ParsedCitation] = []

    for block in blocks:
        raw = block.strip()
        if not raw:
            continue

        arxiv_match = _ARXIV_RE.search(raw)
        arxiv_id = normalize_arxiv_id(arxiv_match.group(1)) if arxiv_match else None

        doi_match = _DOI_RE.search(raw)
        doi = normalize_doi(doi_match.group(0)) if doi_match else None

        title = _extract_title(raw)
        authors = _extract_authors(raw)
        year = extract_year(raw)
        venue = _extract_venue(raw)

        parsed.append(
            ParsedCitation(
                raw=raw,
                title=title,
                authors=authors,
                year=year,
                venue=venue,
                arxiv_id=arxiv_id,
                doi=doi,
            )
        )

    return parsed


def parsed_to_dict(citation: ParsedCitation) -> dict:
    return asdict(citation)
