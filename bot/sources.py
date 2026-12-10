"""Moves links out of a dossier's prose into a numbered source list, and keeps report headings nestable.

Forecasters have no browsing tools, so a URL is only characters to them. They do weigh
sources by name, so the prose keeps short markers like [3] and a compact list that gives
each source's domain, title and date. Full URLs stay in the log and the private comment.
"""
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# One pass, so sources are numbered in order of first appearance:
#   ([label](url))  Sol's citation style -> " [n]"
#   [label](url)    an ordinary Markdown link -> "label [n]"
#   url / `url`     a bare link -> "[n]"
_LINK = re.compile(
    r"\(\s*\[(?P<plabel>[^\]]*)\]\((?P<purl>https?://[^\s)]+)\)\s*\)"
    r"|\[(?P<label>[^\]]*)\]\((?P<url>https?://[^\s)]+)\)"
    r"|`?(?P<bare>https?://[^\s<>\"'`)\]]+)`?"
)
# A line left holding nothing but markers (a dossier's own link list, now converted).
_MARKER_ONLY_LINE = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])?[ \t]*(?:\[\d+\][ \t,;]*)+$", re.M)
_EMPTY_SOURCES_TAIL = re.compile(r"\n[#*\s\d.]*sources?[*:\s]*$", re.I)
_HEADING = re.compile(r"^(#{1,6})([ \t]+)", re.M)


def normalize_url(url: str) -> str:
    """Comparison key: lower-case scheme and host, no utm_* parameters, no fragment or trailing slash."""
    parts = urlsplit(url.strip().rstrip(".,;:"))
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not k.lower().startswith("utm_")]
    host = parts.netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    return urlunsplit(("https" if parts.scheme.lower() == "http" else parts.scheme.lower(), host,
                       parts.path.rstrip("/"), urlencode(query), ""))


def domain(url: str) -> str:
    host = urlsplit(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


class SourceList:
    """Numbered sources; the same URL always gets the same number."""

    def __init__(self) -> None:
        self.items: list[dict] = []
        self._index: dict[str, int] = {}

    def _key(self, url: str, title: str) -> str:
        return normalize_url(url) if url else f"title:{title.strip().casefold()}"

    def find(self, url: str = "", title: str = "") -> int | None:
        return self._index.get(self._key(url, title))

    def add(self, url: str = "", title: str = "", date: str = "") -> int:
        key = self._key(url, title)
        if key in self._index:
            item = self.items[self._index[key] - 1]
            item["title"] = item["title"] or title
            item["date"] = item["date"] or date
            return item["n"]
        n = len(self.items) + 1
        self.items.append({"n": n, "url": url.strip().rstrip(".,;:") if url else "",
                           "domain": domain(url) if url else "", "title": title or "", "date": date or ""})
        self._index[key] = n
        return n


def _title_from_label(label: str, url: str) -> str:
    """A link's text is a usable title unless it is just the domain, a URL or a number."""
    lab = label.strip()
    if not lab or lab.isdigit() or lab.lower().startswith("http") or domain(url) in lab.lower():
        return ""
    return lab


def split_sources(text: str, known: list[dict] | None = None) -> tuple[str, list[dict]]:
    """Replace every link in `text` with a marker [n]; return (prose, sources).

    `known` lists sources the researcher's tool reported outside the text (Gemini's grounding
    chunks, AskNews articles): dicts with url, title, date. An entry with enrich_only=True only
    fills in the title or date of a source the text already cites; others are appended."""
    sources = SourceList()

    def replace(m: re.Match) -> str:
        if m.group("purl"):
            url = m.group("purl")
            return f" [{sources.add(url, _title_from_label(m.group('plabel'), url))}]"
        if m.group("url"):
            label, url = m.group("label").strip(), m.group("url")
            n = sources.add(url, _title_from_label(label, url))
            if not label or label.isdigit() or label.lower().startswith("http"):
                return f"[{n}]"
            return f"{label} [{n}]"
        return f"[{sources.add(m.group('bare'))}]"

    prose = _LINK.sub(replace, text)
    prose = _MARKER_ONLY_LINE.sub("", prose)
    prose = re.sub(r"[ \t]+\[(\d+)\]", r" [\1]", prose)
    prose = re.sub(r"\n{3,}", "\n\n", prose).strip()
    prose = _EMPTY_SOURCES_TAIL.sub("", prose).rstrip()  # the dossier's own list, now emptied

    for k in known or []:
        url, title, date = k.get("url", ""), k.get("title", ""), k.get("date", "")
        if k.get("enrich_only"):
            if sources.find(url, title) is not None:
                sources.add(url, title, date)
        elif url or title:
            sources.add(url, title, date)
    return prose, sources.items


def format_sources(items: list[dict], with_urls: bool) -> str:
    """The list under a dossier. Missing fields stay blank; the entry is kept."""
    if not items:
        return ""
    lines = []
    for s in items:
        fields = [s["domain"], s["title"], s["date"]] + ([s["url"]] if with_urls else [])
        lines.append(f"[{s['n']}] " + " — ".join(f for f in fields if f))
    return "Sources:\n" + "\n".join(lines)


def nest_headings(text: str, top: int) -> str:
    """Shift Markdown headings so the first one sits at level `top` and none sits above it.

    forecasting-tools' report formatter needs the first section to be the highest; a dossier
    that opens with '#' under a '## Dossier X' wrapper broke that (repo TODO #1)."""
    levels = [len(m.group(1)) for m in _HEADING.finditer(text)]
    if not levels:
        return text
    first = levels[0]

    def shift(m: re.Match) -> str:
        level = max(len(m.group(1)), first) - first + top
        return "#" * min(level, 6) + m.group(2)

    return _HEADING.sub(shift, text)
