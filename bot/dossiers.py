"""Builds the three research dossiers for one question, in parallel.
A = Sol with OpenAI native web search (via OpenRouter)
B = Gemini with Google Search grounding + URL context (called directly, not through OpenRouter)
C = AskNews articles + fetched resolution-source page, summarized by Gemini
    (skipped in test runs unless ASKNEWS_IN_TESTS; fails, and its row is dropped, once the credit runs out)
"""
import asyncio
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser

from urllib.parse import urlsplit

import requests
from asknews_sdk import AsyncAskNewsSDK
from forecasting_tools import AskNewsSearcher, GeneralLlm, MetaculusQuestion, clean_indents
from google import genai
from google.genai import types

from bot import config as cfg
from bot.planner import crux_section
from bot.sources import format_sources, nest_headings, normalize_url, split_sources
from bot.target import target_block

URL_RE = re.compile(r"https?://[^\s)\]>\"'<]+")


@dataclass
class RawDossier:
    """What a research route returns when it has more than text: sources its tool reported
    outside the text, and notes for the log (e.g. how each resolution page was fetched)."""
    text: str
    known_sources: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class Dossier:
    raw: str             # exactly as the researcher wrote it
    prose: str           # links replaced by [n] markers, cut at DOSSIER_CHARS
    sources: list[dict]  # n, url, domain, title, date
    prose_chars: int     # prose length before the cut
    meta: dict

    def for_forecasters(self) -> str:
        return "\n\n".join(x for x in (self.prose, format_sources(self.sources, with_urls=False)) if x)

    def for_comment(self) -> str:
        return "\n\n".join(x for x in (self.prose, format_sources(self.sources, with_urls=True)) if x)


GENERAL_SECTIONS = [
    "Current status, as of today, of exactly what the resolution criteria measure. Give dates.",
    "The latest value or state reported by the resolution source named in the criteria, if you can find it.",
    "Scheduled events between now and the resolution date that could move the outcome.",
    "Historical frequencies or ranges given the current state and time remaining, with sample sizes if available.",
    "Evidence pointing each way.",
    "Anything conflicting, stale, or uncertain.",
]


def research_prompt(q: MetaculusQuestion, cruxes: list[dict] | None = None, target: str = "") -> str:
    """All routes get the original criteria, optional target and any planner questions."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    sections = list(GENERAL_SECTIONS)
    crux = crux_section(cruxes or [], number=len(sections) + 1)
    lines = [f"{i}. {t}" for i, t in enumerate(sections, 1)]
    if crux:
        lines.append(crux)
    lines.append(f"{len(sections) + (2 if crux else 1)}. Sources: a list of URLs with publication dates.")
    body = "\n".join(lines)
    head = clean_indents(
        f"""
        You are a research assistant for a professional forecaster. Today is {today} (UTC).
        Do NOT give a probability or a forecast. Gather and organize evidence only.
        Do NOT use or cite metaculus.com: its pages show community forecasts, which must not
        reach the forecaster. Prediction markets (Polymarket, Kalshi, etc.) are allowed.

        Question: {q.question_text}
        Resolution criteria: {q.resolution_criteria}
        Fine print: {q.fine_print}
        Question closes: {q.close_time}. Scheduled to resolve: {q.scheduled_resolution_time}.

        {target_block(target)}

        Date each key claim by observation date (or say unknown). Label it DIRECT if it measures
        the target, PROXY if it measures something related, STALE if superseded or too old for
        the claim, or UNAVAILABLE if you could not verify the requested fact. Explain any mismatch
        briefly. Missing evidence alone does not establish that an event has not happened.

        Write a dossier with these sections:
        """
    )
    return head + body + "\nState units explicitly for every number.\n"


# ---- A: Sol native search ---------------------------------------------------
async def dossier_sol(q: MetaculusQuestion, cruxes=None, target="") -> str:
    llm = GeneralLlm(
        model=cfg.SOL,
        temperature=None,
        timeout=cfg.RESEARCH_TIMEOUT_S,
        allowed_tries=1,
        # exclude_domains is ignored by OpenAI's native engine (per OpenRouter docs); kept in
        # case that changes. The prompt instruction and the log flag are the real guard here.
        plugins=[{"id": "web", "engine": "native", "max_results": 10,
                  "exclude_domains": cfg.EXCLUDED_DOMAINS}],
        web_search_options={"search_context_size": "medium"},
        reasoning={"effort": cfg.RESEARCH_EFFORT},
    )
    return await llm.invoke(research_prompt(q, cruxes, target))


def _sol_searcher() -> GeneralLlm:
    return GeneralLlm(
        model=cfg.SOL, temperature=None, timeout=cfg.RESEARCH_TIMEOUT_S, allowed_tries=1,
        plugins=[{"id": "web", "engine": "native", "max_results": 10, "exclude_domains": cfg.EXCLUDED_DOMAINS}],
        web_search_options={"search_context_size": "medium"},
        reasoning={"effort": cfg.RESEARCH_EFFORT},
    )


async def followup_research(q: MetaculusQuestion, research_question: str) -> str:
    """One targeted search on a factual point the forecasters disagreed about (bot/checks.py).
    Returned without URLs, like the dossiers the forecasters read."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    prompt = clean_indents(f"""
        You are a research assistant for a professional forecaster. Today is {today} (UTC).
        Do NOT give a probability or a forecast. Do NOT use or cite metaculus.com.
        Forecasting question: {q.question_text}
        Resolution criteria: {q.resolution_criteria}

        The forecasters disagree on a factual point. Answer this research question as precisely
        as you can, with dates and sources. If the answer can't be found, say so plainly:
        {research_question}
        """)
    text = await _sol_searcher().invoke(prompt)
    return finish_dossier(text).for_forecasters()


# ---- B: Gemini grounded -----------------------------------------------------
_client: genai.Client | None = None


def _gemini() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


async def dossier_gemini(q: MetaculusQuestion, cruxes=None, target="") -> str:
    resp = await _gemini().aio.models.generate_content(
        model=cfg.GEMINI_MODEL,
        contents=research_prompt(q, cruxes, target),
        config=types.GenerateContentConfig(
            tools=[
                # No domain filter: exclude_domains is Vertex-only and the Developer API rejects it.
                types.Tool(google_search=types.GoogleSearch()),
                types.Tool(url_context=types.UrlContext()),
            ],
            thinking_config=types.ThinkingConfig(thinking_level=cfg.GEMINI_RESEARCH_THINKING),
        ),
    )
    text = resp.text or ""
    if not text.strip():
        raise RuntimeError("Gemini returned an empty dossier")
    chunks = []
    meta = resp.candidates[0].grounding_metadata if resp.candidates else None
    for chunk in (meta.grounding_chunks or []) if meta else []:
        if chunk.web and chunk.web.uri:
            chunks.append((chunk.web.title or "", chunk.web.uri))
    chunks = chunks[:15]
    # Grounding links are expiring vertexaisearch redirects: follow each one now, at research time.
    finals = await asyncio.gather(*[asyncio.to_thread(_resolve_redirect, uri) for _, uri in chunks])
    known = [{"url": final, "title": title} for (title, _), final in zip(chunks, finals)]
    return RawDossier(text, known_sources=known,
                      meta={"grounding_resolved": sum(bool(f) for f in finals), "grounding_total": len(chunks)})


def _resolve_redirect(uri: str) -> str:
    """Final URL behind a grounding redirect, or "" if it can't be followed (the title is kept)."""
    try:
        with requests.get(uri, allow_redirects=True, timeout=10, stream=True,
                          headers={"User-Agent": BROWSER_UA}) as r:
            final = r.url
    except Exception:  # noqa: BLE001 - a dead redirect must not cost the dossier
        return ""
    return "" if "vertexaisearch.cloud.google.com" in final else final


# ---- C: AskNews + resolution page ------------------------------------------
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
_BLOCK_MARKERS = ("just a moment", "performing security verification", "verify you are human",
                  "oops, something went wrong", "enable javascript and cookies", "captcha")
_MD_LINK_RE = re.compile(r"\[[^\]]*\]\([^)]*\)")


_DATED_ROW = re.compile(r"\|[^|\n]*\b(?:19|20)\d\d\b[^|\n]*\|[^\n]*\d")  # "| Dec 24, 2026 | 188.61 | ..."


def _unusable(text: str) -> bool:
    """A block screen, an error page, or a page that is almost only navigation links.
    A page with a real table of dated rows is kept whatever its first lines say: Yahoo Finance
    carries a hidden "Oops, something went wrong" on pages that loaded fine."""
    if len(_DATED_ROW.findall(text)) >= 20:
        return False
    if any(m in text[:4000].lower() for m in _BLOCK_MARKERS):
        return True
    return len(_MD_LINK_RE.sub(" ", text).split()) < 80


class _TextExtractor(HTMLParser):
    """HTML to plain text with the standard library: drops scripts and styles,
    puts table cells on one line separated by ' | '."""
    _BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "tr"}

    def __init__(self) -> None:
        super().__init__()
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        elif tag in self._BLOCK:
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript"):
            self._skip = max(0, self._skip - 1)

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.out.append(data.strip() + " ")


def _html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    lines = [" ".join(line.split()) for line in "".join(parser.out).splitlines()]
    return "\n".join(line for line in lines if line)


def _looks_tabular(lines: list[str]) -> bool:
    """Many lines, most of them carrying a delimiter or a date: a table or a series."""
    rows = [x for x in lines if x.strip()]
    if len(rows) < 50:
        return False
    date = re.compile(r"\b(19|20)\d\d\b")
    hits = sum(1 for x in rows if x.count(",") >= 2 or x.count("|") >= 2 or "\t" in x or date.search(x))
    return hits >= 0.6 * len(rows)


_SKIP_HOSTS = ("metaculus.com",)  # never fetched: a question page can show the community forecast
_WIKI_PROJECT = re.compile(r"wikipedia\.org/wiki/(?:Wikipedia|Help|Talk):", re.I)  # policy, help, talk: never data


def resolution_urls(*texts: str, k: int = 2) -> list[str]:
    """The first k distinct external links in the criteria and fine print.
    Drops Markdown escapes ('\\&' -> '&'), Metaculus pages and Wikipedia's own policy pages."""
    out, seen = [], set()
    for u in URL_RE.findall(" ".join(t or "" for t in texts)):
        u = u.replace("\\", "").rstrip(".,;:*_`")
        host = urlsplit(u).netloc.lower()
        if any(host == h or host.endswith("." + h) for h in _SKIP_HOSTS) or _WIKI_PROJECT.search(u):
            continue
        key = normalize_url(u)
        if key not in seen:
            seen.add(key)
            out.append(u)
        if len(out) == k:
            break
    return out


_ROW_DATE = re.compile(r"\b((?:19|20)\d\d)-(\d\d)-(\d\d)\b"
                       r"|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? (\d{1,2}), ((?:19|20)\d\d)\b", re.I)
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


def _newest_first(lines: list[str]) -> bool:
    """True if a table's dated rows run from newest to oldest, as on Yahoo Finance."""
    days = []
    for line in lines:
        if m := _ROW_DATE.search(line):
            y, mo, d, name, d2, y2 = m.groups()
            days.append((int(y), int(mo), int(d)) if y else (int(y2), _MONTHS.index(name.lower()) + 1, int(d2)))
    down = sum(a > b for a, b in zip(days, days[1:]))
    up = sum(a < b for a, b in zip(days, days[1:]))
    return len(days) >= 20 and down > 2 * up


def _keep_recent(text: str, limit: int) -> str:
    """Pages within the limit pass whole. A long table keeps its first 20 lines (the headers)
    and as much of its end, the newest rows, as fits, or its top if the newest rows come first.
    Any other long page is cut as before."""
    if len(text) <= limit:
        return text
    lines = text.splitlines()
    if not _looks_tabular(lines):
        return text[:limit]
    if _newest_first(lines):  # the newest rows are at the top, so drop the bottom
        cut = text[: limit - 60].rsplit("\n", 1)[0]
        return f"{cut}\n... ({len(lines) - cut.count(chr(10)) - 1} older rows omitted) ..."
    head = "\n".join(lines[:20])
    budget = limit - len(head) - 80
    tail: list[str] = []
    for line in reversed(lines[20:]):
        if budget - len(line) - 1 < 0:
            break
        tail.append(line)
        budget -= len(line) + 1
    omitted = len(lines) - 20 - len(tail)
    return f"{head}\n... ({omitted} older rows omitted) ...\n" + "\n".join(reversed(tail))


def _shape_after(text: str) -> dict:
    if len(text) <= cfg.PAGE_CHARS:
        kept = "whole"
    else:
        kept = "head+newest rows" if _looks_tabular(text.splitlines()) else "first chars"
    return page_shape(text, kept)


def page_shape(text: str, kept: str) -> dict:
    """Logged with each fetch, to see why a long table was or wasn't trimmed to its newest rows."""
    lines = text.splitlines()
    return {"raw_chars": len(text), "lines": len(lines), "longest_line": max((len(x) for x in lines), default=0),
            "tabular": _looks_tabular(lines), "kept": kept}


# FRED never answers a request that claims to be a browser, but serves an honest one at once.
BOT_UA = "futureeval-bot (https://github.com/yanky007/futurreeval-bot)"
_FRED_SERIES = re.compile(r"^https?://fred\.stlouisfed\.org/(?:series|data)/([A-Za-z0-9_]+)", re.I)


def _fetch_fred(series: str) -> str:
    """A FRED series from the site's own CSV download: every value, newest last."""
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": series}, timeout=30,
                     headers={"User-Agent": BOT_UA})
    r.raise_for_status()
    if not r.text.lstrip().lower().startswith(("observation_date", "date")):
        raise RuntimeError("unusable page")
    return r.text


def _fetch_direct(url: str) -> str:
    r = requests.get(url, timeout=30, headers={"User-Agent": BROWSER_UA, "Accept": "*/*"})
    r.raise_for_status()
    ctype = r.headers.get("Content-Type", "").lower()
    text = _html_to_text(r.text) if "html" in ctype else r.text
    if _unusable(text) and "html" in ctype:
        raise RuntimeError("unusable page")
    return text


def _fetch_raw(url: str, direct_first: bool = False) -> tuple[str, str]:
    """The whole page as text, untrimmed: (text, how). Jina Reader first, then a direct request
    from the runner if Jina errors or returns a block screen or a page of navigation links.
    direct_first (for data downloads such as CSV files) reverses the order.
    A FRED series is read from FRED's own CSV download first."""
    def jina() -> str:
        r = requests.get(f"https://r.jina.ai/{url}", timeout=30)
        r.raise_for_status()
        if _unusable(r.text):
            raise RuntimeError("unusable page")
        return r.text

    routes = [("direct", _fetch_direct), ("jina", jina)] if direct_first else [("jina", jina), ("direct", _fetch_direct)]
    if m := _FRED_SERIES.match(url):
        routes.insert(0, ("fred csv", lambda: _fetch_fred(m.group(1).upper())))
    errors = []
    for how, fn in routes:
        try:
            return (fn(url) if how == "direct" else fn()), how
        except Exception as e:  # noqa: BLE001
            errors.append(f"{how}: {'unusable page' if str(e) == 'unusable page' else type(e).__name__}")
    raise RuntimeError("; ".join(errors))


def _fetch_page(url: str) -> tuple[str, str, dict]:
    """Returns (text, how, shape): how is 'jina', 'direct' or 'fred csv'; shape describes the page before
    trimming (see page_shape). Raises if every route fails."""
    text, how = _fetch_raw(url)
    return _keep_recent(text, cfg.PAGE_CHARS), how, _shape_after(text)


class SourceDisabled(RuntimeError):
    """A research source switched off by configuration (not a failure)."""


async def _latest_news(query: str) -> tuple[str, list[dict]]:
    """AskNews 'latest news' search only (the library also runs a 10-article archive search;
    dropped to stretch the credit). Formatting reuses the library's."""
    s = AskNewsSearcher()  # reads and validates the credentials
    async with AsyncAskNewsSDK(client_id=s.client_id, client_secret=s.client_secret,
                               api_key=s.api_key, scopes={"news"}) as ask:
        resp = await ask.news.search_news(query=query, n_articles=cfg.ASKNEWS_ARTICLES,
                                          return_type="both", strategy="latest news")
    articles = resp.as_dicts
    if not articles:
        return "No articles were found.\n", []
    known = [{"url": str(a.article_url), "title": a.eng_title or "",
              "date": a.pub_date.strftime("%Y-%m-%d") if a.pub_date else "", "enrich_only": True}
             for a in articles]
    return "Here are the relevant news articles:\n\n" + s._format_articles(articles), known


async def dossier_asknews(q: MetaculusQuestion, cruxes=None, target="") -> str:
    if not cfg.use_asknews():
        raise SourceDisabled("AskNews disabled (USE_ASKNEWS=false)")
    news, known = await _latest_news(q.question_text)
    urls = resolution_urls(q.resolution_criteria, q.fine_print)
    pages, fetches = [], []
    for u in urls:
        try:
            text, how, shape = await asyncio.to_thread(_fetch_page, u)
            pages.append(f"### {u}\n" + text)
            fetches.append({"url": u, "how": how, "chars": len(text), "shape": shape})
        except Exception as e:  # a failed page fetch should not kill the dossier
            pages.append(f"### {u}\n(fetch failed: {type(e).__name__})")
            fetches.append({"url": u, "how": "failed", "error": str(e)[:200]})
    raw = (
        "## News articles (AskNews)\n" + news
        + "\n\n## Resolution-source pages\n" + ("\n\n".join(pages) or "(no URL in the criteria)")
    )
    summarizer = GeneralLlm(
        model=cfg.GEMINI_LITELLM, temperature=None, timeout=cfg.RESEARCH_TIMEOUT_S,
        reasoning_effort="low",
    )
    prompt = (
        research_prompt(q, cruxes, target)
        + "\n\nBuild the dossier using ONLY the material below. Do not add outside facts.\n\n"
        + raw[: cfg.RAW_CHARS]
    )
    return RawDossier(await summarizer.invoke(prompt), known_sources=known, meta={"fetches": fetches})


SOURCES = {
    "A": ("Sol web search", dossier_sol),
    "B": ("Gemini grounded search", dossier_gemini),
    "C": ("AskNews + resolution page", dossier_asknews),
}


def finish_dossier(res: "RawDossier | str") -> Dossier:
    """Links out of the prose into a numbered list; the cap applies to the prose only."""
    raw = res if isinstance(res, RawDossier) else RawDossier(str(res))
    prose, sources = split_sources(raw.text, raw.known_sources)
    return Dossier(raw=raw.text, prose=prose[: cfg.DOSSIER_CHARS], sources=sources,
                   prose_chars=len(prose), meta=raw.meta)


async def build_dossiers(q: MetaculusQuestion, cruxes: list[dict] | None = None, target: str = ""
                        ) -> tuple[dict[str, Dossier], dict[str, str]]:
    """Returns (dossiers that succeeded, errors for the ones that failed)."""
    keys = list(SOURCES)
    results = await asyncio.gather(
        *[asyncio.wait_for(SOURCES[k][1](q, cruxes, target), timeout=cfg.RESEARCH_TIMEOUT_S + 30) for k in keys],
        return_exceptions=True,
    )
    dossiers, errors = {}, {}
    for k, res in zip(keys, results):
        text = res.text if isinstance(res, RawDossier) else str(res)
        if isinstance(res, BaseException) or not text.strip():
            errors[k] = f"{type(res).__name__}: {res}"[:300]
        else:
            dossiers[k] = finish_dossier(res)
    return dossiers, errors


def source_flags(text: str) -> dict[str, list[str]]:
    """Which excluded (community-forecast) and prediction-market domains a dossier mentions."""
    low = (text or "").lower()
    return {
        "excluded": [d for d in cfg.EXCLUDED_DOMAINS if d in low],
        "markets": [d for d in cfg.MARKET_DOMAINS if d in low],
    }


def combine_dossiers(dossiers: dict[str, str], errors: dict[str, str]) -> str:
    """The research section of the private comment. Inner headings are nested under each
    '## Dossier X' heading so the library's report formatter accepts them."""
    parts = [f"## Dossier {k}: {SOURCES[k][0]}\n{nest_headings(v, 3)}" for k, v in dossiers.items()]
    parts += [f"## Dossier {k}: FAILED ({e})" for k, e in errors.items()]
    return "\n\n".join(parts)
