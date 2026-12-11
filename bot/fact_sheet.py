"""Computed fact sheet for questions resolved by a data series (structural review, Mechanism 1).

No model calls. For each resolution URL in the criteria and fine print (and any CSV or JSON
download linked from those pages), fetch the whole page, look for a table of dated values, and,
if one is found, compute a fixed set of statistics defined only by the question's window:
the latest value and date, recent values, and how the series has moved over past windows of the
same length as the time left. The raw latest rows are shown beside it so a forecaster can check
the parse. A page without a clean single-value series yields no fact sheet, never a guess.
"""
import asyncio
import logging
import re
from datetime import date, datetime, timedelta, timezone

import numpy as np

from bot.dossiers import _fetch_raw, resolution_urls

logger = logging.getLogger(__name__)

MIN_ROWS = 12          # a table shorter than this is not treated as a series
MIN_RUN = 8            # parsed rows must sit together, as a table does
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), "ymd"),
    (re.compile(r"\b(\d{4})/(\d{1,2})/(\d{1,2})\b"), "ymd"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), "mdy"),
    (re.compile(rf"\b{_MON}\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.I), "Mdy"),
    (re.compile(rf"\b(\d{{1,2}})\s+{_MON},?\s+(\d{{4}})\b", re.I), "dMy"),
]
_NUM = re.compile(r"(?<![\w.])[-−]?\d[\d,]*(?:\.\d+)?(?![\w.])")
_DATA_LINK = re.compile(r"https?://[^\s)\"'<>\]]+?(?:\.csv|\.json|[?&](?:format|fmt|output)=(?:csv|json)|graph\.csv\?[^\s)\"'<>\]]*)[^\s)\"'<>\]]*", re.I)


def _month(tok: str) -> int:
    return MONTHS.index(tok[:3].lower()) + 1


def find_date(line: str) -> tuple[date, tuple[int, int]] | None:
    for rx, kind in _DATE_PATTERNS:
        m = rx.search(line)
        if not m:
            continue
        g = m.groups()
        try:
            if kind == "ymd":
                d = date(int(g[0]), int(g[1]), int(g[2]))
            elif kind == "mdy":
                d = date(int(g[2]), int(g[0]), int(g[1]))
            elif kind == "Mdy":
                d = date(int(g[2]), _month(g[0]), int(g[1]))
            else:
                d = date(int(g[2]), _month(g[1]), int(g[0]))
        except ValueError:
            continue
        return d, m.span()
    return None


def _numbers(text: str) -> list[float]:
    out = []
    for tok in _NUM.findall(text):
        try:
            out.append(float(tok.replace(",", "").replace("−", "-")))
        except ValueError:
            pass
    return out


def parse_long(text: str, today: date) -> tuple[list[tuple[date, float]], list[str], bool]:
    """Rows with a date and numbers. Returns (series, raw rows, single_valued) for the longest
    block of consecutive parsed rows. single_valued is False when rows carry several numbers
    (open/high/low/close and the like): then no statistic is computed, since the column that
    resolves the question can't be known from the page alone."""
    blocks, block = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        if "http" in line or "](" in line:  # a link or citation line is never a data row
            if block:
                blocks.append(block)
            block = []
            continue
        hit = find_date(line)
        if hit and date(1900, 1, 1) <= hit[0] <= today:
            d, (a, b) = hit
            nums = _numbers(line[:a] + " " + line[b:])
            if nums:
                block.append((d, nums, line.strip()))
            continue  # a dated row with no value (a holiday, a blank) doesn't end the table
        if block:
            blocks.append(block)
        block = []
    if block:
        blocks.append(block)
    blocks = [b for b in blocks if len(b) >= MIN_RUN]
    if not blocks:
        return [], [], True
    # Several tables on one page: take the one with the newest date, never a merge of them
    best = max(blocks, key=lambda b: (max(d for d, _, _ in b), len(b)))
    single = sum(len(n) == 1 for _, n, _ in best) >= 0.7 * len(best)
    by_date: dict[date, float] = {}
    for d, nums, _ in best:
        by_date[d] = nums[0]
    series = sorted(by_date.items())
    rows = [r for _, _, r in sorted(best, key=lambda x: x[0])]
    return series, rows, single


def _cells(line: str) -> list[str]:
    """Split a table row, keeping empty cells so columns stay aligned."""
    if "|" in line:
        parts = line.strip().split("|")
        if parts and parts[0].strip() == "":
            parts = parts[1:]
        if parts and parts[-1].strip() == "":
            parts = parts[:-1]
    elif "\t" in line:
        parts = line.split("\t")
    elif "," in line and not re.search(r"\d,\d{3}", line):
        parts = line.split(",")
    else:
        parts = re.split(r"\s{2,}|\s(?=[-−]?\d)", line.strip())
    return [p.strip() for p in parts]


def parse_wide(text: str, today: date) -> tuple[list[tuple[date, float]], list[str]]:
    """A year-by-month table (a header naming the months, one row per year), read as a
    monthly series dated at each month's end. Blank or missing months are skipped."""
    lines = [x for x in text.splitlines() if x.strip()]
    found = []
    for i, line in enumerate(lines):
        cells = [c.lower() for c in _cells(line) if c]
        months = [c for c in cells if c[:3] in MONTHS and len(c) <= 9]
        if len(months) < 10:
            continue
        series, raw = [], []
        for row in lines[i + 1:]:
            parts = _cells(row)
            if not parts or not re.fullmatch(r"(19|20)\d{2}", parts[0]):
                if series and len(raw) >= 3:
                    break
                continue
            year = int(parts[0])
            vals = parts[1:13]
            for m, v in enumerate(vals, 1):
                nums = _numbers(v)
                if len(nums) != 1:
                    continue
                end = (date(year + (m == 12), m % 12 + 1, 1) - timedelta(days=1))
                if end <= today + timedelta(days=31):
                    series.append((min(end, today), nums[0]))
            raw.append(row.strip())
        if len(series) >= MIN_ROWS:
            found.append((sorted(dict(series).items()), raw))
    if not found:
        return [], []
    # Several tables on one page (one per decade, say): take the one with the newest date
    return max(found, key=lambda f: (f[0][-1][0], len(f[0])))


def window_stats(series: list[tuple[date, float]], horizon_days: int) -> dict | None:
    """Changes over every past window as long as the time left. A fine series (daily, weekly)
    is measured from each observation to the last one within horizon_days (accepting 80% of the
    span); a coarse one (monthly, against a few weeks left) in whole steps of its own spacing."""
    if horizon_days < 1 or len(series) < MIN_ROWS:
        return None
    ds = np.array([d.toordinal() for d, _ in series])
    vs = np.array([v for _, v in series], dtype=float)
    spacing = float(np.median(np.diff(ds)))
    coarse = spacing * 3 > horizon_days
    steps = max(1, round(horizon_days / spacing)) if coarse else 0
    ch, up, down = [], [], []
    for i in range(len(ds)):
        if coarse:
            k = i + steps
            if k >= len(ds):
                break
        else:
            k = int(np.searchsorted(ds, ds[i] + horizon_days, side="right")) - 1
            if k <= i or ds[k] - ds[i] < 0.8 * horizon_days:
                continue
        seg = vs[i:k + 1]
        ch.append(seg[-1] - seg[0])
        up.append(seg.max() - seg[0])
        down.append(seg.min() - seg[0])
    if len(ch) < 5:
        return None
    q = lambda a, p: float(np.percentile(a, p))  # noqa: E731
    return {"windows": len(ch), "steps": steps,
            "change": {p: q(ch, p) for p in (5, 25, 50, 75, 95)},
            "max_rise": {p: q(up, p) for p in (50, 95)},
            "max_fall": {p: q(down, p) for p in (5, 50)}}


def _fmt(x: float) -> str:
    s = f"{x:,.2f}" if abs(x) >= 10 else f"{x:.3f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def render(url: str, how: str, series, rows, stats, horizon, res_date, single: bool) -> str:
    first, last = series[0][0], series[-1][0]
    span = (last - first).days / max(1, len(series) - 1)
    kind = "daily" if span < 2 else "weekly" if span < 10 else "monthly" if span < 40 else "periodic"
    lines = [f"Source: {url} (fetched via {how}); parsed as a {kind} table of {len(series)} dated values "
             f"from {first} to {last}. Values are in the source's own units."]
    if not single:
        lines.append("The rows carry several numbers each, so no statistic is computed; the latest rows follow.")
    else:
        lines.append(f"Latest value: {_fmt(series[-1][1])} on {last}.")
        lines.append("Recent values: " + "; ".join(f"{d}: {_fmt(v)}" for d, v in series[-8:]) + ".")
        if stats:
            c, u, dn = stats["change"], stats["max_rise"], stats["max_fall"]
            length = (f"{stats['steps']} step(s) of this table" if stats.get("steps") else "that length")
            lines.append(f"From {last} to the scheduled resolution date {res_date} is {horizon} days. "
                         f"Over the {stats['windows']} past windows of {length}:")
            lines.append(f"- change from start to end: 5th percentile {_fmt(c[5])}, 25th {_fmt(c[25])}, "
                         f"median {_fmt(c[50])}, 75th {_fmt(c[75])}, 95th {_fmt(c[95])}")
            lines.append(f"- highest value reached minus the start: median {_fmt(u[50])}, 95th {_fmt(u[95])}")
            lines.append(f"- lowest value reached minus the start: median {_fmt(dn[50])}, 5th percentile {_fmt(dn[5])}")
    lines.append("Raw rows as fetched (latest last):")
    lines += ["    " + r[:200] for r in rows[-6:]]
    return "\n".join(lines)


def _resolution_date(q) -> date | None:
    t = getattr(q, "scheduled_resolution_time", None) or getattr(q, "close_time", None)
    return t.date() if isinstance(t, datetime) else None


def sheet_from_text(url: str, how: str, text: str, q, today: date) -> dict | None:
    """A fact sheet from one page, or a dict with empty text and the reason there is none, or
    None when the page holds no table at all."""
    candidates, reasons = [], []
    series, rows, single = parse_long(text, today)
    if len(series) >= MIN_ROWS:
        if single:
            candidates.append((series, rows))
        else:  # which column resolves the question can't be told from the page
            reasons.append("multi-column rows")
    wide, wrows = parse_wide(text, today)
    if wide:
        candidates.append((wide, wrows))
    if not candidates:
        return {"text": "", "reason": reasons[0]} if reasons else None
    series, rows = max(candidates, key=lambda c: (c[0][-1][0], len(c[0])))  # the newest table
    ords = [d.toordinal() for d, _ in series]
    spacing = float(np.median(np.diff(ords)))
    age = (today - series[-1][0]).days
    if age > max(14, 3 * spacing):
        return {"text": "", "reason": f"stale: newest value {series[-1][0]} is {age} days old"}
    res = _resolution_date(q)
    horizon = (res - series[-1][0]).days if res else 0
    stats = window_stats(series, horizon) if res else None
    return {"url": url, "how": how, "points": len(series), "single_valued": True,
            "latest": [str(series[-1][0]), series[-1][1]], "stats": stats,
            "text": render(url, how, series, rows, stats, horizon, res, True)}


async def build_fact_sheet(q) -> dict | None:
    """The fact sheet for one question, or a record of why there is none. Never raises."""
    today = datetime.now(timezone.utc).date()
    tried = []
    try:
        urls = resolution_urls(q.resolution_criteria, q.fine_print)
        for url in urls:
            try:
                text, how = await asyncio.to_thread(_fetch_raw, url)
            except Exception as e:  # noqa: BLE001
                tried.append({"url": url, "error": str(e)[:200]})
                continue
            links = [u for u in dict.fromkeys(_DATA_LINK.findall(text))][:2]
            for link in links:  # a linked download, when the page offers one, is the cleaner source
                try:
                    data, dhow = await asyncio.to_thread(_fetch_raw, link, True)
                except Exception as e:  # noqa: BLE001
                    tried.append({"url": link, "error": str(e)[:200]})
                    continue
                sheet = sheet_from_text(link, dhow, data, q, today)
                if sheet and sheet.get("text"):
                    return {**sheet, "tried": tried}
                tried.append({"url": link, "result": (sheet or {}).get("reason", "no series")})
            sheet = sheet_from_text(url, how, text, q, today)
            if sheet and sheet.get("text"):
                return {**sheet, "tried": tried}
            tried.append({"url": url, "result": (sheet or {}).get("reason", "no series")})
    except Exception as e:  # noqa: BLE001
        logger.warning(f"fact sheet failed: {e}")
        tried.append({"error": f"{type(e).__name__}: {e}"[:200]})
    return {"text": "", "tried": tried}
