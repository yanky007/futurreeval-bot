"""Checks that act only when they fire (implementation plan, Release 3). A question that passes
them comes out unchanged.

Sanity checks, on each forecast:
  - in code: a binary rationale whose stated probability differs from the parsed one; a
    multiple-choice answer whose probabilities don't add to about 1 before cleanup; a date
    forecast that puts probability on dates already past when the rationale says otherwise.
  - by a light model (the parser, Luna): does the forecast contradict a fact the research reports
    as already settled? Disagreeing about the future is not a contradiction.
  A flagged forecast is redone once with the reason added. If it is flagged again, Opus decides
  whether to drop it; a forecast is dropped only if another one remains, and the question is
  marked for review.

Disagreement check (1x3 only): when the three models are far apart (thresholds set from the
logs so that about one question in ten fires), a model classifies the disagreement. FACTUAL:
one targeted follow-up search, then all three forecasts are redone with it. JUDGMENT: left
alone, since averaging is the right answer to it.
"""
import asyncio
import logging
import re
from datetime import datetime, timezone

import numpy as np
from forecasting_tools import BinaryQuestion, DateQuestion, MultipleChoiceQuestion, clean_indents

from bot.dossiers import followup_research

logger = logging.getLogger(__name__)

# About the 90th percentile of the spread between the three models' average forecasts on the
# 55 logged 3x3 runs (35 originals + 20 reruns): binary 0.97 log-odds, MC 0.18, numeric 0.60.
SPREAD_THRESHOLDS = {"binary": 0.95, "mc": 0.17, "numeric": 0.60}
CHECK_TIMEOUT_S = 180
STATUS_CHARS = 3_000   # how much of each dossier's opening (its current-status part) the checker sees


def _kind(q) -> str:
    if isinstance(q, BinaryQuestion):
        return "binary"
    if isinstance(q, MultipleChoiceQuestion):
        return "mc"
    return "numeric"


def _options(v):
    return v["predicted_options"] if isinstance(v, dict) and "predicted_options" in v else v


def _quantile(points, u):
    ps = [x["p"] for x in points]
    vs = [x["v"] for x in points]
    return float(np.interp(u, ps, vs))


def _shown_range(q) -> tuple[float | None, float | None]:
    """The range the question displays. A discrete question stores its bounds at bin edges (half
    a step outside the outcomes), so raw values there read as impossible ones, like -0.05 inches."""
    lo = getattr(q, "nominal_lower_bound", None)
    hi = getattr(q, "nominal_upper_bound", None)
    lo = lo if lo is not None else getattr(q, "lower_bound", None)
    hi = hi if hi is not None else getattr(q, "upper_bound", None)
    as_float = lambda x: x.timestamp() if isinstance(x, datetime) else x  # noqa: E731
    return as_float(lo), as_float(hi)


def _show(q, x: float) -> str:
    lo, hi = _shown_range(q)
    if lo is not None and x < lo:
        x = lo
    if hi is not None and x > hi:
        x = hi
    if isinstance(q, DateQuestion):
        return datetime.fromtimestamp(x, tz=timezone.utc).strftime("%Y-%m-%d")
    return f"{x:.6g}"


def summarize_forecast(q, value) -> str:
    k = _kind(q)
    if k == "binary":
        return f"Probability of Yes: {float(value) * 100:.1f}%"
    if k == "mc":
        return "; ".join(f"{o['option_name']}: {o['probability'] * 100:.1f}%" for o in _options(value))
    pts = sorted(value, key=lambda x: x["p"])
    qs = ", ".join(f"{int(u * 100)}th: {_show(q, _quantile(pts, u))}" for u in (0.05, 0.25, 0.5, 0.75, 0.95))
    lo, hi = _shown_range(q)
    rng = f" Possible outcomes run from {_show(q, lo)} to {_show(q, hi)}." if lo is not None and hi is not None else ""
    return f"Percentiles: {qs}.{rng} A percentile at the lowest possible outcome means that much probability sits exactly there."


# ---- sanity checks -------------------------------------------------------------------------
_PROB = re.compile(r"Probability\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*%", re.I)


def code_flag(bot, q, record) -> str | None:
    if not record.get("ok"):
        return None
    k = _kind(q)
    if k == "binary":
        stated = _PROB.findall(record.get("reasoning") or "")
        if stated and abs(float(stated[-1]) / 100 - float(record["value"])) > 0.015:
            return (f"The rationale ends with {stated[-1]}% but the forecast was read as "
                    f"{float(record['value']) * 100:.1f}%. State one final probability.")
    if k == "mc":
        raw = getattr(bot, "mc_raw_sums", {}).get((q.id_of_post, record["cell"]))
        if raw is not None and abs(raw - 1) > 0.03:
            return f"The option probabilities added up to {raw * 100:.0f}%, not 100%. Give probabilities that add up to 100%."
    if isinstance(q, DateQuestion):
        now = datetime.now(timezone.utc).timestamp()
        pts = sorted(record["value"], key=lambda x: x["v"])
        if pts and pts[0]["v"] < now:
            past = float(np.interp(now, [x["v"] for x in pts], [x["p"] for x in pts]))
            if past > 0.05 and not re.search(r"Probability before today\s*:\s*([1-9]\d*(?:\.\d+)?)\s*%", record.get("reasoning") or "", re.I):
                return (f"The forecast puts {past * 100:.0f}% on dates before today, but the rationale doesn't say the "
                        "event already happened. Check whether it has.")
    return None


def _status_context(bot, q) -> str:
    pid = q.id_of_post
    parts = []
    sheet = (getattr(bot, "fact_sheets", {}).get(pid) or {}).get("text")
    if sheet:
        parts.append("Fact sheet (computed in code):\n" + sheet)
    for k, text in getattr(bot, "dossiers", {}).get(pid, {}).items():
        parts.append(f"Dossier {k}, opening:\n{text[:STATUS_CHARS]}")
    return "\n\n".join(parts)


def contradiction_prompt(bot, q, record) -> str:
    return clean_indents(f"""
        You check a forecast for one kind of error only: a forecast that contradicts a fact the
        research reports as ALREADY SETTLED as of today. Examples: a threshold already crossed, an
        event already held or announced, a running total or maximum already past a value the
        forecast treats as unlikely, a deadline already passed. A different judgment about what
        will happen next is NOT an error. If the research is unclear or conflicting, that is not
        an error either.

        Question: {q.question_text}
        Resolution criteria: {q.resolution_criteria}
        Fine print: {q.fine_print}

        Research (openings of each dossier):
        {_status_context(bot, q)}

        The forecast: {summarize_forecast(q, record['value'])}

        Reply with exactly one line: PASS, or FLAG: <the settled fact, and how the forecast contradicts it>.
        """)


def _parse_flag(reply: str) -> str | None:
    for line in (reply or "").splitlines()[::-1]:
        m = re.match(r"\s*\**\s*FLAG\s*\**\s*:\s*(.+)", line, re.I)
        if m:
            return m.group(1).strip()
        if re.match(r"\s*\**\s*PASS\b", line, re.I):
            return None
    return None


async def model_flag(bot, q, record) -> str | None:
    try:
        reply = await asyncio.wait_for(bot.get_llm("parser", "llm").invoke(contradiction_prompt(bot, q, record)),
                                       timeout=CHECK_TIMEOUT_S)
    except Exception as e:  # noqa: BLE001 - a failed check passes; it never costs a forecast
        logger.warning(f"{q.page_url}: contradiction check failed: {e}")
        return None
    return _parse_flag(reply)


async def opus_confirms_drop(bot, q, record, reason: str) -> tuple[bool, str]:
    prompt = clean_indents(f"""
        A reviewer flagged this forecast twice for contradicting a fact the research reports as
        already settled. The forecast was redone once with the reviewer's reason and flagged again.
        Decide whether it should be dropped from the average. Drop it only if the contradiction is
        real and clear; a judgment you disagree with is not a reason to drop it.

        Question: {q.question_text}
        Resolution criteria: {q.resolution_criteria}

        Research (openings of each dossier):
        {_status_context(bot, q)}

        The forecast: {summarize_forecast(q, record['value'])}
        The reviewer's reason: {reason}
        The forecaster's rationale (end):
        {(record.get('reasoning') or '')[-4000:]}

        Reply with one line: DROP: <reason> or KEEP: <reason>.
        """)
    try:
        reply = await asyncio.wait_for(bot.forecasters["opus"].invoke(prompt), timeout=CHECK_TIMEOUT_S)
    except Exception as e:  # noqa: BLE001
        return False, f"confirmation failed ({type(e).__name__}); kept"
    m = re.search(r"\b(DROP|KEEP)\s*:\s*(.+)", reply or "", re.I)
    if not m:
        return False, "no clear answer; kept"
    return m.group(1).upper() == "DROP", m.group(2).strip()[:300]


async def _flag(bot, q, record) -> tuple[str | None, str]:
    reason = code_flag(bot, q, record)
    if reason:
        return reason, "code"
    reason = await model_flag(bot, q, record)
    return reason, "model" if reason else ""


async def sanity_pass(bot, q, cells, runs):
    pid = q.id_of_post
    runs = list(runs)
    log = bot.checks.setdefault(pid, [])

    async def one(i):
        run = runs[i]
        if isinstance(run, BaseException) or run is None:
            return
        record, _ = run
        reason, by = await _flag(bot, q, record)
        entry = {"check": "sanity", "cell": record["cell"], "flag": reason, "by": by}
        log.append(entry)
        if not reason:
            return
        note = ("## Reviewer note\nA reviewer flagged your previous forecast on this question: "
                f"{reason}\nCheck this against the research before you answer.")
        try:
            runs[i] = await bot._forecast_cell(q, cells[i], notes=record.get("notes", []) + [note], record=record)
        except Exception as e:  # noqa: BLE001 - keep the first forecast if the redo fails
            entry["redo"] = f"failed: {type(e).__name__}"
            record.update({k: v for k, v in record["history"][-1].items()})
            return
        record, _ = runs[i]
        reason2, by2 = await _flag(bot, q, record)
        entry.update(redo="done", flag_after_redo=reason2, by_after_redo=by2)
        if not reason2:
            return
        others = sum(1 for j, r in enumerate(runs) if j != i and not isinstance(r, BaseException) and r is not None)
        drop, why = await opus_confirms_drop(bot, q, record, reason2)
        entry.update(opus=("DROP" if drop else "KEEP"), opus_reason=why)
        if drop and others:
            record.update(ok=False, dropped=True)
            runs[i] = None
            bot.review.add(pid)

    await asyncio.gather(*[one(i) for i in range(len(runs))])
    return runs


# ---- disagreement check --------------------------------------------------------------------
def spread(q, records) -> float:
    k = _kind(q)
    vals = [r["value"] for r in records]
    if k == "binary":
        z = [np.log(min(max(v, .005), .995) / (1 - min(max(v, .005), .995))) for v in vals]
        return float(max(z) - min(z))
    if k == "mc":
        p = np.array([[o["probability"] for o in _options(v)] for v in vals])
        return float((p.max(0) - p.min(0)).max())
    iv = [(_quantile(sorted(v, key=lambda x: x["p"]), .25), _quantile(sorted(v, key=lambda x: x["p"]), .75)) for v in vals]
    inter = max(0.0, min(b for _, b in iv) - max(a for a, _ in iv))
    union = max(b for _, b in iv) - min(a for a, _ in iv)
    return float(1 - inter / union) if union > 0 else 0.0


def classify_prompt(q, records) -> str:
    blocks = "\n\n".join(
        f"=== {r['model']} ({summarize_forecast(q, r['value'])}) ===\n{(r.get('reasoning') or '')[-8000:]}"
        for r in records)
    return clean_indents(f"""
        Three forecasters read the same research and disagree. Decide why.

        Question: {q.question_text}
        Resolution criteria: {q.resolution_criteria}

        {blocks}

        FACTUAL: they disagree mainly because they rely on different facts, or one missed or
        misread a fact that research could settle.
        JUDGMENT: they share the facts and weigh them differently.

        Reply with one line: FACTUAL: <one research question that would settle the factual point>
        or JUDGMENT: <one line on what they weigh differently>.
        """)


def _parse_class(reply: str) -> tuple[str, str] | None:
    m = re.search(r"\b(FACTUAL|JUDGMENT|JUDGEMENT)\s*:\s*(.+)", reply or "", re.I)
    if not m:
        return None
    return ("FACTUAL" if m.group(1).upper() == "FACTUAL" else "JUDGMENT"), m.group(2).strip()[:500]


async def classify(bot, q, records) -> tuple[str, str, str]:
    prompt = classify_prompt(q, records)
    for who, llm in (("luna", bot.get_llm("parser", "llm")), ("opus", bot.forecasters["opus"])):
        try:
            got = _parse_class(await asyncio.wait_for(llm.invoke(prompt), timeout=CHECK_TIMEOUT_S))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"{q.page_url}: disagreement classifier ({who}) failed: {e}")
            continue
        if got:
            return got[0], got[1], who
    return "UNCLEAR", "", ""


async def disagreement_pass(bot, q, cells, runs):
    pid = q.id_of_post
    runs = list(runs)
    live = [i for i, r in enumerate(runs) if not isinstance(r, BaseException) and r is not None]
    if len(live) < 2:
        return runs
    records = [runs[i][0] for i in live]
    s = spread(q, records)
    limit = SPREAD_THRESHOLDS[_kind(q)]
    entry = {"check": "disagreement", "spread": round(s, 4), "threshold": limit, "fired": s >= limit}
    bot.checks.setdefault(pid, []).append(entry)
    if s < limit:
        return runs
    label, detail, who = await classify(bot, q, records)
    entry.update(kind=label, detail=detail, classified_by=who)
    if label != "FACTUAL":
        return runs
    try:
        found = await asyncio.wait_for(followup_research(q, detail), timeout=CHECK_TIMEOUT_S + 120)
    except Exception as e:  # noqa: BLE001
        entry["followup"] = f"failed: {type(e).__name__}"
        return runs
    entry["followup"] = found
    note = ("## Follow-up research\nThe forecasters disagreed on a factual point, so a researcher was asked: "
            f"{detail}\n\n{found}")
    redo = await asyncio.gather(*[bot._forecast_cell(q, cells[i], notes=runs[i][0].get("notes", []) + [note],
                                                     record=runs[i][0]) for i in live], return_exceptions=True)
    for i, r in zip(live, redo):
        if isinstance(r, BaseException):  # keep the first forecast if the redo fails
            rec = runs[i][0]
            rec.update({k: v for k, v in rec["history"][-1].items()})
        else:
            runs[i] = r
    entry["spread_after"] = round(spread(q, [runs[i][0] for i in live if runs[i] is not None]), 4)
    return runs
