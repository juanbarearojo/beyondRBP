from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List
from urllib.parse import quote

import requests


USER_AGENT = "ANTRAG-LangGraph/2.0"


def _request_json(url: str, params: Dict[str, Any], timeout: int) -> Any:
    last_err: Exception | None = None
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    for attempt in range(3):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
            content_type = (resp.headers.get("content-type") or "").lower()
            if "json" not in content_type and "javascript" not in content_type:
                raise ValueError(f"Unexpected content-type: {content_type}")
            return resp.json()
        except Exception as e:
            last_err = e
            if attempt < 2:
                time.sleep(0.3 * (attempt + 1))
    raise RuntimeError(f"JSON request failed: {last_err}")


def _request_text(url: str, params: Dict[str, Any], timeout: int) -> str:
    last_err: Exception | None = None
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(3):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.text
        except Exception as e:
            last_err = e
            if attempt < 2:
                time.sleep(0.3 * (attempt + 1))
    raise RuntimeError(f"Text request failed: {last_err}")


def _clean_text(text: Any) -> str:
    s = str(text or "").strip()
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _wiki_search(query: str, timeout: int) -> List[Dict[str, str]]:
    data = _request_json(
        "https://en.wikipedia.org/w/api.php",
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": 2,
            "format": "json",
            "utf8": 1,
        },
        timeout=timeout,
    )
    out: List[Dict[str, str]] = []
    items = data.get("query", {}).get("search", [])
    if not isinstance(items, list):
        return out
    for it in items[:2]:
        title = _clean_text(it.get("title", ""))
        snippet = _clean_text(it.get("snippet", ""))
        if not title or not snippet:
            continue
        url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
        out.append(
            {
                "title": title,
                "text": snippet,
                "source": url,
                "source_type": "wikipedia",
            }
        )
    return out


def _wikidata_search(query: str, timeout: int) -> List[Dict[str, str]]:
    data = _request_json(
        "https://www.wikidata.org/w/api.php",
        {
            "action": "wbsearchentities",
            "search": query,
            "language": "en",
            "format": "json",
            "limit": 2,
        },
        timeout=timeout,
    )
    out: List[Dict[str, str]] = []
    items = data.get("search", [])
    if not isinstance(items, list):
        return out
    for it in items[:2]:
        qid = _clean_text(it.get("id", ""))
        label = _clean_text(it.get("label", ""))
        desc = _clean_text(it.get("description", ""))
        text = desc or _clean_text(it.get("match", {}).get("text", ""))
        if not qid or not label or not text:
            continue
        out.append(
            {
                "title": f"{label} ({qid})",
                "text": text,
                "source": f"https://www.wikidata.org/wiki/{qid}",
                "source_type": "wikidata",
            }
        )
    return out


def _openalex_search(query: str, timeout: int) -> List[Dict[str, str]]:
    data = _request_json(
        "https://api.openalex.org/works",
        {
            "search": query,
            "per-page": 2,
        },
        timeout=timeout,
    )
    out: List[Dict[str, str]] = []
    items = data.get("results", [])
    if not isinstance(items, list):
        return out
    for it in items[:2]:
        title = _clean_text(it.get("title", ""))
        if not title:
            continue
        year = it.get("publication_year")
        concepts = it.get("concepts", []) if isinstance(it.get("concepts"), list) else []
        concept_names = []
        for c in concepts[:3]:
            if isinstance(c, dict):
                name = _clean_text(c.get("display_name", ""))
                if name:
                    concept_names.append(name)
        text_parts = []
        if isinstance(year, int):
            text_parts.append(f"publication_year={year}")
        if concept_names:
            text_parts.append("topics=" + ", ".join(concept_names))
        text = "; ".join(text_parts).strip() or "OpenAlex indexed work related to query."
        source = _clean_text(it.get("id", "")) or "https://api.openalex.org/"
        out.append(
            {
                "title": title,
                "text": text,
                "source": source,
                "source_type": "openalex",
            }
        )
    return out


def _arxiv_search(query: str, timeout: int) -> List[Dict[str, str]]:
    xml_text = _request_text(
        "https://export.arxiv.org/api/query",
        {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": 2,
        },
        timeout=timeout,
    )
    root = ET.fromstring(xml_text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    out: List[Dict[str, str]] = []
    for entry in root.findall("atom:entry", ns)[:2]:
        title = _clean_text(entry.findtext("atom:title", default="", namespaces=ns))
        summary = _clean_text(entry.findtext("atom:summary", default="", namespaces=ns))
        link = _clean_text(entry.findtext("atom:id", default="", namespaces=ns))
        if not title or not summary:
            continue
        out.append(
            {
                "title": title,
                "text": summary[:400],
                "source": link or "https://arxiv.org/",
                "source_type": "arxiv",
            }
        )
    return out


def multi_source_search(query: str, state: Dict[str, Any]) -> List[Dict[str, str]]:
    timeout = int(state.get("search_timeout", 12))
    providers = [
        ("wikipedia", _wiki_search),
        ("wikidata", _wikidata_search),
        ("openalex", _openalex_search),
        ("arxiv", _arxiv_search),
    ]
    used = state.get("web_sources_used", [])
    if not isinstance(used, list):
        used = []

    evidence: List[Dict[str, str]] = []
    for provider_name, fn in providers:
        try:
            items = fn(query, timeout)
        except Exception:
            items = []
        if not items:
            continue
        used.append(provider_name)
        evidence.extend(items[:2])

    # Deduplicate providers while preserving order.
    seen = set()
    state["web_sources_used"] = [p for p in used if not (p in seen or seen.add(p))]
    return evidence

