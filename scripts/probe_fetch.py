import requests, time
UA=("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36")
def t(name,url,**kw):
    s=time.time()
    try:
        r=requests.get(url,timeout=25,**kw); b=r.text
        print(f"{name:34s} {r.status_code} {len(b):7d} {time.time()-s:4.1f}s {r.headers.get('Content-Type','')[:30]} | {b[:110]!r} ... {b[-60:]!r}",flush=True)
    except Exception as e: print(f"{name:34s} {type(e).__name__} {time.time()-s:4.1f}s",flush=True)
br={"headers":{"User-Agent":UA,"Accept":"*/*"}}; bot={"headers":{"User-Agent":"futureeval-bot (github.com/yanky007/futurreeval-bot)"}}
for i in ("DGS10","BAMLH0A0HYM2"):
    c=f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={i}"
    t(f"FRED csv browser-UA {i}",c,**br); t(f"FRED csv bot-UA {i}",c,**bot); t(f"FRED csv default-UA {i}",c)
    t(f"FRED csv 1y bot-UA {i}",c+"&cosd=2025-12-01",**bot)
    t(f"FRED page bot-UA {i}",f"https://fred.stlouisfed.org/series/{i}",**bot)
    t(f"FRED page jina {i}",f"https://r.jina.ai/https://fred.stlouisfed.org/series/{i}")
    t(f"FRED csv jina {i}",f"https://r.jina.ai/{c}")
for s in ("NVDA","PRAX","AAPL","ES%3DF"):
    p=f"https://finance.yahoo.com/quote/{s}/history/"
    for k in range(3): t(f"Yahoo jina try{k+1} {s}","https://r.jina.ai/"+p); time.sleep(6)
    t(f"Yahoo page {s}",p,**br)
    t(f"Yahoo chart data {s}",f"https://query1.finance.yahoo.com/v8/finance/chart/{s}?range=1y&interval=1d",**br)
t("MarketWatch jina","https://r.jina.ai/https://www.marketwatch.com/investing/bond/tmbmkit-10y")
