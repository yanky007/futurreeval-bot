"""Which evidence and which model each forecast uses.

3x3 (ONE_BY_THREE off): every model on every dossier that succeeded, one dossier per forecast.
1x3 (ONE_BY_THREE on): one forecast per model, each reading every dossier that succeeded. The
order is a balanced shuffle: the dossiers' cyclic rotations, so each dossier comes first for
exactly one model, assigned to the models at random. The seed is the post ID and run ID, so a
run can be reproduced, and each forecast logs the order it read.
"""
import random
from contextvars import ContextVar
from dataclasses import dataclass

from bot import config as cfg


@dataclass(frozen=True)
class Cell:
    dossier: str                 # "A", "B", "C", or "ALL" in the 1x3
    model: str
    order: tuple[str, ...] = ()  # 1x3 only: the order this model reads the dossiers in

    @property
    def label(self) -> str:
        if self.order:
            return f"{self.model}[{''.join(self.order)}]"
        return f"{self.dossier}x{self.model}"


# Set while one forecast runs, so get_llm("default") can return that cell's model.
CURRENT_CELL: ContextVar[Cell | None] = ContextVar("current_cell", default=None)


def balanced_orders(available: list[str], models: list[str], seed: str) -> dict[str, tuple[str, ...]]:
    rng = random.Random(seed)
    ds = list(available)
    rng.shuffle(ds)
    if len(ds) >= 2:
        rotations = [tuple(ds[i:] + ds[:i]) for i in range(len(ds))]
    else:
        rotations = [tuple(ds)]
    ms = list(models)
    rng.shuffle(ms)
    orders = {}
    for i, m in enumerate(ms):
        orders[m] = rotations[i] if i < len(rotations) else rng.choice(rotations)
    return orders


def grid(available_dossiers: list[str], seed: str = "", one_by_three: bool | None = None) -> list[Cell]:
    """The cells to run. 3x3: row by row; a failed dossier drops its row (no rerouting).
    1x3: one cell per model over every dossier that succeeded."""
    if one_by_three is None:
        from bot.features import on
        one_by_three = on("ONE_BY_THREE")
    rows = [d for d in cfg.DOSSIERS if d in available_dossiers]
    if not rows:
        raise ValueError("No dossiers available")
    if one_by_three:
        orders = balanced_orders(rows, list(cfg.MODELS), seed)
        return [Cell(dossier="ALL", model=m, order=orders[m]) for m in cfg.MODELS]
    return [Cell(dossier=d, model=m) for d in rows for m in cfg.MODELS]


def assign_cell(k: int, available_dossiers: list[str]) -> Cell:
    """Map forecast number k (0 .. len(grid)-1) to a cell (3x3 numbering)."""
    return grid(available_dossiers, one_by_three=False)[k]
