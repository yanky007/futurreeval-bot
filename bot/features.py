"""Switches for every change made after Release 1, so the live bot can run any subset.

Each switch is read at call time from an environment variable of the same name ("true" or
"false"); without one, DEFAULTS applies. A workflow can set them in its env block, so the live
bot and a test branch can differ without a code change.

Tier, in the structural review's terms: 1 = output unchanged where its trigger is absent;
2 = adds information; 3 = changes judgment (held for scored outcomes by the selection rule).
"""
import os

DEFAULTS = {
    "PLANNER": True,               # Tier 2*: question-specific research questions (bot/planner.py)
    "SPECIALIST_BRIEFS": True,     # Tier 3*: shared core + a brief per research route
    "FACT_SHEET": True,            # Tier 2: computed statistics from the resolution series
    "ONE_BY_THREE": True,          # Tier 2: each model reads all dossiers, shuffled order
    "SANITY_CHECKS": True,         # Tier 1: act only when a check fires
    "DISAGREEMENT_CHECK": True,    # Tier 1: act only when the models are far apart
    "STATUS_QUO_PROCEDURE": True,  # Tier 3: base rate -> current state -> what moves you
    "MC_GEOMETRIC": True,          # Tier 3: pool multiple choice like binary
    "POINT_MASS_QUESTION": True,   # Tier 3: ask for P(exactly a closed bound) directly
}
# * the planner and the briefs change what research looks for, so research can't be replayed;
#   they rest on side-by-side runs rather than a replay guarantee.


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
