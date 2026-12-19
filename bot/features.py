"""Switches for each optional stage of the bot, so a run can use any subset.

Each switch is read at call time from an environment variable of the same name ("true" or
"false"); without one, DEFAULTS applies. A workflow can set them in its env block, so the live
bot and a test branch can differ without a code change.

Each switch has a tier: 1 = output unchanged unless its trigger fires; 2 = adds information;
3 = changes judgment, so it should ultimately be judged on resolved questions.
"""
import os

DEFAULTS = {
    "TARGET_SPEC": True,           # shared, provisional reading of the resolution criteria
    "PLANNER": False,              # Tier 2*: question-specific research questions (bot/planner.py)
    "FACT_SHEET": False,           # Tier 2: computed statistics from the resolution series
    "ONE_BY_THREE": True,          # Tier 2: each model reads all dossiers, shuffled order
    "SANITY_CHECKS": True,         # only code flags trigger a retry
    "DISAGREEMENT_CHECK": True,    # Tier 1: act only when the models are far apart
    "STATUS_QUO_PROCEDURE": True,  # conditional reference class, counterevidence and estimate
    "EVIDENCE_TEST": False,        # Tier 3, on trial: discount evidence that would turn up whatever the outcome (bot/prompt_rules.py)
    "MC_GEOMETRIC": False,         # Tier 3: pool multiple choice like binary (aggregation only; invisible in reasoning)
    "POINT_MASS_QUESTION": True,   # Tier 3: ask for P(exactly a closed bound) directly
}
# * the planner changes what research looks for, so research can't be replayed; it rests on
#   side-by-side runs rather than a replay guarantee.


def on(name: str) -> bool:
    if name not in DEFAULTS:
        raise KeyError(f"Unknown feature switch: {name}")
    raw = os.getenv(name)
    if raw is None:
        return DEFAULTS[name]
    return raw.strip().lower() not in ("false", "0", "no", "off")


def snapshot() -> dict[str, bool]:
    """Every switch's value for this run, for the log."""
    return {k: on(k) for k in DEFAULTS}
