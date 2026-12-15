"""Rules pasted into every forecasting prompt (replaces the template's 'Today is ...' line)."""
from datetime import datetime, timezone

from bot import features


def forecast_rules() -> str:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    reasoning = "Start from a base rate or reference class, then adjust for the specific evidence."
    if features.on("STATUS_QUO_PROCEDURE"):
        reasoning = """Use a reference class that fits the current state and time remaining. Give its source and base rate, or explain why no defensible reference class is available.
- Address the strongest evidence against your estimate and how much weight it deserves.
- Show how your main assumption translates into your numerical forecast. Distinguish estimates from measured quantities."""
    return f"""Today is {today} (UTC).
Rules you must follow:
- This question has NOT been resolved yet. Unless you find clear, dated evidence that the resolution criteria are already met (or can no longer be met), treat the outcome as undecided.
- Keep three things separate: the forecasting deadline, whether the underlying event has already happened, and the official resolution. The question being open for forecasts does NOT mean the event hasn't happened. Judge the current evidence against the exact resolution criteria.
- Read the resolution criteria and fine print literally. Where they differ from the question title, the criteria win.
- For any deadline ("before X", "by X", "on or after X"), state exactly which dates count, using the fine print. Count the days left from today.
- Before giving any number, state its unit and scale (per day vs per month, millions vs raw count, percent vs fraction) and check it matches the question's unit.
- {reasoning}"""


# ---- STATUS_QUO_PROCEDURE (bot/features.py) ----------------------------------------------
# "Put extra weight on the status quo" pushed forecasters in opposite directions on the same
# question (structural review, Mechanism 3). These replace it with steps every model runs alike.
_SQ_STEP = "(b) The status quo outcome if nothing changed."
_SQ_STEP_NEW = "(b) The current state and what would have to change for each outcome."
_SQ_BINARY = ("You write your rationale remembering that good forecasters put extra weight on the status quo "
              "outcome since the world changes slowly most of the time.")
_SQ_MC = ("You write your rationale remembering that (1) good forecasters put extra weight on the status quo "
          "outcome since the world changes slowly most of the time, and (2)")
_SQ_NEW = "Explain which evidence moves your estimate and in which direction."


def status_quo_procedure(prompt: str) -> str:
    prompt = prompt.replace(_SQ_STEP, _SQ_STEP_NEW)
    prompt = prompt.replace(_SQ_BINARY, _SQ_NEW)
    return prompt.replace(_SQ_MC, _SQ_NEW + " Remember that")


# ---- POINT_MASS_QUESTION (bot/features.py) ------------------------------------------------
# Percentiles can't state a lump such as "40% chance of exactly zero". At a CLOSED bound the
# forecaster is asked for it directly, and it is pinned just inside the bound.
def _shown(question, which: str):
    nominal = getattr(question, f"nominal_{which}_bound", None)
    return nominal if nominal is not None else getattr(question, f"{which}_bound")


def point_mass_prompt(question) -> tuple[str, str]:
    explain, lines = [], []
    unit = getattr(question, "unit_of_measure", "") or ""
    if not question.open_lower_bound:
        explain.append(f"- Probability of exactly the lower bound: the chance the outcome is exactly {_shown(question, 'lower')} "
                       f"{unit}, if it can be. Write 0% if it can't.")
        lines.append("Probability of exactly the lower bound: XX%")
    if not question.open_upper_bound:
        explain.append(f"- Probability of exactly the upper bound: the chance the outcome is exactly {_shown(question, 'upper')} "
                       f"{unit}, if it can be. Write 0% if it can't.")
        lines.append("Probability of exactly the upper bound: XX%")
    return "\n".join(explain), "\n".join(lines)


def point_mass_anchors(question, stated: dict) -> list[tuple[float, float]]:
    """(cumulative probability, value) anchors for stated point masses at closed bounds, placed
    just inside the bound so the CDF jumps there. A stated 0% adds nothing: it only says there is
    no lump."""
    lo, hi = float(question.lower_bound), float(question.upper_bound)
    eps = 1e-6 * (hi - lo)
    out = []
    if not question.open_lower_bound and stated.get("at_lower", 0) > 0:
        out.append((min(stated["at_lower"], 0.99), lo + eps))
    if not question.open_upper_bound and stated.get("at_upper", 0) > 0:
        out.append((max(1 - stated["at_upper"], 0.01), hi - eps))
    return out
