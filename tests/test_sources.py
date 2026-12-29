"""Links out of the prose, headings nested, resolution-page fetch fallback. No network."""
import re

import pytest
from bot import config as cfg
from bot import dossiers as D
from bot.sources import format_sources, nest_headings, normalize_url, split_sources

SOL_STYLE = """## 1. Current status
Lake Mead stood at 1,041.5 ft on Dec 7 ([usbr.gov](https://www.usbr.gov/lc/region/g4000/hourly/levels.html?utm_source=openai)).
Reclamation's 24-month study ([Reclamation 24-Month Study](https://www.usbr.gov/lc/region/g4000/24mo.pdf)) projects a rise.
Same page again ([usbr.gov](https://www.usbr.gov/lc/region/g4000/hourly/levels.html)).

## 7. Sources
- https://www.usbr.gov/lc/region/g4000/24mo.pdf
- `https://www.cpc.ncep.noaa.gov/products/predictions/long_range/` (Dec 7, 2026)
"""


def test_no_url_left_in_prose_and_every_marker_resolves():
    prose, items = split_sources(SOL_STYLE)
    assert "http" not in prose
    assert {int(n) for n in re.findall(r"\[(\d+)\]", prose)} <= {s["n"] for s in items}
    urls = {normalize_url(u) for u in re.findall(r"https?://[^\s)`]+", SOL_STYLE)}
    assert urls == {normalize_url(s["url"]) for s in items}  # nothing lost, utm/duplicates merged
    assert len(items) == 3


def test_link_text_becomes_title_unless_it_is_just_the_domain():
    _, items = split_sources(SOL_STYLE)
    by_domain = {s["title"] for s in items if s["domain"] == "usbr.gov"}
    assert by_domain == {"", "Reclamation 24-Month Study"}


def test_list_only_lines_dropped_but_dated_lines_kept():
    prose, _ = split_sources(SOL_STYLE)
    assert "\n- [2]\n" not in prose + "\n"  # a bare link line is gone
    assert "(Dec 7, 2026)" in prose  # a date the researcher wrote stays readable


def test_known_sources_enrich_or_append():
    text = "Rates rose [Reuters](https://www.reuters.com/a)."
    known = [{"url": "https://reuters.com/a/", "title": "Fed hikes", "date": "2026-12-01", "enrich_only": True},
             {"url": "https://apnews.com/b", "title": "Unrelated", "date": "2026-12-02", "enrich_only": True},
             {"url": "https://ft.com/c", "title": "Grounding hit"}]
    prose, items = split_sources(text, known)
    assert prose == "Rates rose Reuters [1]."
    assert items[0]["date"] == "2026-12-01"  # AskNews date filled in for a cited article
    assert [s["domain"] for s in items] == ["reuters.com", "ft.com"]  # uncited AskNews article not added


def test_source_list_keeps_entries_with_missing_fields():
    _, items = split_sources("See https://example.org/x and [EIA](https://www.eia.gov/y).")
    short, full = format_sources(items, with_urls=False), format_sources(items, with_urls=True)
    assert "[1] example.org" in short and "http" not in short
    assert "https://www.eia.gov/y" in full


def test_prose_cap_exempts_source_list(monkeypatch):
    monkeypatch.setattr(cfg, "DOSSIER_CHARS", 50)
    d = D.finish_dossier("x" * 200 + " https://example.org/a")
    assert len(d.prose) == 50 and d.prose_chars > 50
    assert d.for_forecasters().endswith("[1] example.org")


def test_nest_headings_puts_first_heading_at_top_level():
    text = "# Title\nintro\n## A\n### a1\n## B"
    assert nest_headings(text, 3) == "### Title\nintro\n#### A\n##### a1\n#### B"
    assert nest_headings("### 1. Status\n# Stray", 3) == "### 1. Status\n### Stray"  # nothing above top
    assert nest_headings("no headings #here", 3) == "no headings #here"


def test_combined_research_passes_the_report_formatter():
    from forecasting_tools.data_models.markdown_tree import MarkdownTree
    ds = {"A": "# Dossier title\n## 1. Status\ntext", "B": "### 1. Status\ntext", "C": "plain"}
    md = D.combine_dossiers(ds, {})
    MarkdownTree.report_sections_to_markdown(MarkdownTree.turn_markdown_into_report_sections(md), 3)


# ---- resolution page fetch: Jina first, direct request if Jina is blocked or useless ----
class Resp:
    def __init__(self, text, status=200, ctype="text/html"):
        self.text, self.status_code, self.headers = text, status, {"Content-Type": ctype}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


ARTICLE = "<html><body><script>x()</script><p>" + "Real words about the reservoir. " * 40 + "</p></body></html>"


def test_jina_page_used_when_fine(monkeypatch):
    calls = []
    monkeypatch.setattr(D.requests, "get", lambda url, **kw: calls.append(url) or Resp("word " * 200, ctype="text/plain"))
    text, how, shape = D._fetch_page("https://example.org/p")
    assert how == "jina" and len(calls) == 1


@pytest.mark.parametrize("jina", [Resp("Just a moment... performing security verification", ctype="text/plain"),
                                  Resp("", status=451), Resp("[Home](/) [About](/about) " * 30, ctype="text/plain")])
def test_direct_fallback_when_jina_blocked_errors_or_is_only_links(monkeypatch, jina):
    def get(url, **kw):
        return jina if url.startswith("https://r.jina.ai/") else Resp(ARTICLE)
    monkeypatch.setattr(D.requests, "get", get)
    text, how, shape = D._fetch_page("https://example.org/p")
    assert how == "direct" and "Real words about the reservoir." in text and "x()" not in text


def test_both_routes_failing_raises(monkeypatch):
    monkeypatch.setattr(D.requests, "get", lambda url, **kw: Resp("", status=403))
    with pytest.raises(RuntimeError, match="jina: .*direct: "):
        D._fetch_page("https://example.org/p")


def test_long_table_keeps_headers_and_newest_rows():
    rows = ["Year,Jan,Feb,Mar"] + [f"{y},{y}.1,{y}.2,{y}.3" for y in range(1935, 2027)] * 3
    out = D._keep_recent("\n".join(rows), 1500)
    assert len(out) <= 1500 and out.startswith("Year,Jan")
    assert out.rstrip().endswith("2026,2026.1,2026.2,2026.3") and "older rows omitted" in out


def test_long_prose_is_cut_as_before():
    text = "word " * 5000
    assert D._keep_recent(text, 1000) == text[:1000]


def test_resolution_urls_skip_metaculus_and_wiki_policy_unescape_and_dedupe():
    criteria = ("Resolves per https://www.weather.gov/wrh/Climate?wfo=okx\\&tab=nowdata. "
                "Terms as in https://www.metaculus.com/faq/#definitions and https://www.metaculus.com/questions/46010")
    fine = ("Same page: https://www.weather.gov/wrh/Climate?wfo=okx&tab=nowdata ; edits per "
            "https://en.wikipedia.org/wiki/Wikipedia:Edit_warring ; list at "
            "https://en.wikipedia.org/wiki/List_of_Falcon_9_and_Falcon_Heavy_launches#2026 and https://fred.stlouisfed.org/x")
    assert D.resolution_urls(criteria, fine) == [
        "https://www.weather.gov/wrh/Climate?wfo=okx&tab=nowdata",
        "https://en.wikipedia.org/wiki/List_of_Falcon_9_and_Falcon_Heavy_launches#2026",
    ]
    assert D.resolution_urls(None, None) == []


def test_fetch_logs_page_shape(monkeypatch):
    rows = "\n".join(f"{y},{y}.1,{y}.2" for y in range(1900, 2027)) * 20
    monkeypatch.setattr(D.requests, "get", lambda url, **kw: Resp(rows, ctype="text/plain"))
    text, how, shape = D._fetch_page("https://example.org/table")
    assert shape["tabular"] and shape["kept"] == "head+newest rows" and shape["raw_chars"] == len(rows)


def test_wikipedia_data_pages_are_kept():
    text = "https://en.wikipedia.org/wiki/Template:2026_Atlantic_hurricane_season and https://en.wikipedia.org/wiki/Talk:X"
    assert D.resolution_urls(text) == ["https://en.wikipedia.org/wiki/Template:2026_Atlantic_hurricane_season"]


def _yahoo(n=260):
    from datetime import date, timedelta
    return [f"| {(date(2026, 12, 24) - timedelta(days=i)).strftime('%b %d, %Y')} | {500 - i}.10 | {500 - i}.20 | 1,000 |" for i in range(n)]


def test_newest_first_table_keeps_its_newest_rows():
    out = D._keep_recent("\n".join(["| Date | Open | Close | Volume |"] + _yahoo()), 3000)
    assert len(out) <= 3000 and "Dec 24, 2026" in out and "Nov 20, 2026" in out
    assert "older rows omitted" in out and "Apr 10, 2026" not in out


def test_page_with_a_real_table_is_kept_despite_a_hidden_error_message():
    assert not D._unusable("Oops, something went wrong\n" + "\n".join(_yahoo(60)))
    assert D._unusable("Oops, something went wrong. Try again later. " * 20)


@pytest.mark.parametrize("path", ["series/DGS10", "data/dgs10", "series/DGS10?cid=1"])
def test_fred_series_come_from_its_csv_download(monkeypatch, path):
    calls = []

    def get(url, **kw):
        calls.append((url, kw))
        return Resp("observation_date,DGS10\n2026-12-23,5.03\n2026-12-24,5.04\n", ctype="application/csv")
    monkeypatch.setattr(D.requests, "get", get)
    text, how, shape = D._fetch_page(f"https://fred.stlouisfed.org/{path}")
    assert how == "fred csv" and text.rstrip().endswith("5.04")
    assert calls[0][1]["params"] == {"id": "DGS10"} and "Mozilla" not in calls[0][1]["headers"]["User-Agent"]


def test_fred_falls_back_to_the_page(monkeypatch):
    def get(url, **kw):
        return Resp("", status=500) if "fredgraph" in url else Resp("word " * 200, ctype="text/plain")
    monkeypatch.setattr(D.requests, "get", get)
    assert D._fetch_page("https://fred.stlouisfed.org/series/DGS10")[1] == "jina"
