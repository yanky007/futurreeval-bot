"""Question-specific research questions ("cruxes"), written before research starts.

The three forecasting models plan one after another. The first proposes up to 3 cruxes; each
later planner sees the list, endorses the ones it thinks matter and may add up to 2 that are
missing. Code pools the result: every crux is kept, ordered by how many planners back it. No model
merges or rewrites the list. Every researcher then answers the base questions plus all cruxes.

Planners also get the provisional target (bot/target.py), marked as provisional, beside the original
criteria. The order rotates by post ID so that no model always goes first. If every planner fails, the
research prompt is exactly what it was without a planner.
"""
import asyncio
import logging
import re

from forecasting_tools import MetaculusQuestion, clean_indents

from bot.target import target_block

logger = logging.getLogger(__name__)

PLANNER_TIMEOUT_S = 180
FIRST_MAX = 3
ADD_MAX = 2
MODELS = ("sol", "opus", "gemini")

BASE_QUESTIONS = """\
1. Current status, as of today, of exactly what the resolution criteria measure.
2. The latest value or state reported by the resolution source.
3. Scheduled events between now and the resolution date that could move the outcome.
4. Base rates or reference classes with numbers.
5. Evidence pointing each way.
6. Anything conflicting, stale, or uncertain."""


def planner_order(post_id: int) -> list[str]:
    k = (post_id or 0) % len(MODELS)
    return list(MODELS[k:] + MODELS[:k])


def _question_block(q: MetaculusQuestion, target: str = "") -> str:
    block = clean_indents(f"""
        Question: {q.question_text}
        Resolution criteria: {q.resolution_criteria}
        Fine print: {q.fine_print}
        Background: {q.background_info}
        Question closes: {q.close_time}. Scheduled to resolve: {q.scheduled_resolution_time}.
        """)
    return f"{block}\n\n{target_block(target)}" if target else block


def first_prompt(q: MetaculusQuestion, target: str = "") -> str:
    return clean_indents(f"""
        You are planning the research for a forecasting question. You will NOT forecast it.
        Three researchers will search the web for the forecaster. They already answer these
        standard questions for every forecast:
        {BASE_QUESTIONS}

        {_question_block(q, target)}

        Propose up to {FIRST_MAX} additional research questions specific to this forecast: the
        facts whose answers would most change the probability. Each must be answerable by
        research today (a fact, a number, a date, a schedule, an official statement, a market
        price), not a request for a judgment or a forecast. Do not restate the standard
        questions. Fewer is fine if fewer matter.

        Write each on its own line, starting with "CRUX:". If none would add value, write "NONE".
        """)


def later_prompt(q: MetaculusQuestion, cruxes: list[dict], target: str = "") -> str:
    listed = "\n".join(f"{i}. {c['text']}" for i, c in enumerate(cruxes, 1)) or "(none yet)"
    return clean_indents(f"""
        You are planning the research for a forecasting question. You will NOT forecast it.
        Three researchers will search the web for the forecaster. They already answer these
        standard questions for every forecast:
        {BASE_QUESTIONS}

        {_question_block(q, target)}

        Other planners proposed these additional, question-specific research questions:
        {listed}

        1. For each listed question you think matters for this forecast, write "ENDORSE: <number>".
        2. If an important fact is still missing, add up to {ADD_MAX} questions, each on its own
           line starting with "ADD:". Each must be answerable by research today (a fact, a number,
           a date, a schedule, an official statement, a market price), not a judgment. Do not
           reword a listed question or restate the standard ones.
        If you endorse nothing and add nothing, write "NONE".
        """)


_LINE = re.compile(r"^\s*(?:[-*]\s*)?\**(CRUX|ADD|ENDORSE)\**\s*:\s*(.+?)\s*$", re.I | re.M)


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", s.casefold()).split())


def parse_reply(text: str, kind: str, n_listed: int) -> tuple[list[str], list[int]]:
    """(new questions, endorsed numbers). kind is 'CRUX' for the first planner, 'ADD' later."""
    new, endorsed = [], []
    for tag, body in _LINE.findall(text or ""):
        tag = tag.upper()
        if tag == kind:
            body = body.strip().strip('*"').strip()
            if len(body) > 10:
                new.append(body)
        elif tag == "ENDORSE":
            endorsed += [int(x) for x in re.findall(r"\d+", body) if 1 <= int(x) <= n_listed]
    limit = FIRST_MAX if kind == "CRUX" else ADD_MAX
    return new[:limit], sorted(set(endorsed))


def pool(cruxes: list[dict]) -> list[dict]:
    """All cruxes, most-backed first; ties keep the order they were proposed in."""
    ranked = sorted(enumerate(cruxes), key=lambda ic: (-len(ic[1]["backed_by"]), ic[0]))
    return [c for _, c in ranked]


async def plan_cruxes(q: MetaculusQuestion, llms: dict, target: str = "") -> dict:
    """llms maps model name -> object with `async invoke(prompt) -> str` (the forecasters).
    Without a target, the prompts are exactly as they would be with no target step."""
    order = [m for m in planner_order(q.id_of_post) if m in llms]
    cruxes: list[dict] = []
    raw, errors = {}, {}
    for i, model in enumerate(order):
        prompt = first_prompt(q, target) if not cruxes else later_prompt(q, cruxes, target)
        try:
            reply = await asyncio.wait_for(llms[model].invoke(prompt), timeout=PLANNER_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 - a planner failing must not cost the forecast
            errors[model] = f"{type(e).__name__}: {e}"[:300]
            continue
        raw[model] = reply
        new, endorsed = parse_reply(reply, "CRUX" if not cruxes else "ADD", len(cruxes))
        for n in endorsed:
            if model not in cruxes[n - 1]["backed_by"]:
                cruxes[n - 1]["backed_by"].append(model)
        seen = {_norm(c["text"]) for c in cruxes}
        for text in new:
            if _norm(text) not in seen:
                cruxes.append({"text": text, "proposed_by": model, "backed_by": [model]})
                seen.add(_norm(text))
    return {"order": order, "cruxes": pool(cruxes), "raw": raw, "errors": errors}


def crux_section(cruxes: list[dict], number: int = 7) -> str:
    """The research prompt's extra section; empty when there are no cruxes."""
    if not cruxes:
        return ""
    lines = "\n".join(f"   {chr(97 + i)}. {c['text']}" for i, c in enumerate(cruxes))
    return (f"{number}. Question-specific research questions. Answer each one, with dates and sources. "
            "If you can't find an answer, write \"not found\".\n" + lines)
