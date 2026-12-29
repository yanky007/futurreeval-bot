"""Reads a few resolution pages with the bot's own code. Free: no model calls."""
import sys

from bot import dossiers as D

URLS = ["https://fred.stlouisfed.org/series/DGS10", "https://fred.stlouisfed.org/series/BAMLH0A0HYM2",
        "https://fred.stlouisfed.org/data/WCICL", "https://finance.yahoo.com/quote/NVDA/history/",
        "https://finance.yahoo.com/quote/PRAX/history/", "https://finance.yahoo.com/quote/ES%3DF/history/",
        "https://www.marketwatch.com/investing/bond/tmbmkit-10y",
        "https://w3.saj.usace.army.mil/h2o/reports/r-oke365.html"]
for url in sys.argv[1:] or URLS:
    try:
        text, how, shape = D._fetch_page(url)
        rows = [x for x in text.splitlines() if D._ROW_DATE.search(x)]
        print(f"OK    {url}  via {how}, {len(text)} chars, {shape['kept']}, {len(rows)} dated rows")
        for x in rows[:3] + rows[-2:]:
            print("        " + x[:150])
    except Exception as e:  # noqa: BLE001
        print(f"FAIL  {url}  {type(e).__name__}: {e}")
