"""The grid: which dossier and which model each forecast uses (3x3, or fewer rows if a dossier failed)."""
from contextvars import ContextVar
from dataclasses import dataclass

from bot import config as cfg


@dataclass(frozen=True)
class Cell:
    dossier: str
    model: str

    @property
    def label(self) -> str:
        return f"{self.dossier}x{self.model}"


# Set while one forecast runs, so get_llm("default") can return that cell's model.
CURRENT_CELL: ContextVar[Cell | None] = ContextVar("current_cell", default=None)


def grid(available_dossiers: list[str]) -> list[Cell]:
    """The cells to run, row by row: every model on every dossier that succeeded.
    A failed dossier drops its whole row; its cells are not rerouted to other dossiers."""
    rows = [d for d in cfg.DOSSIERS if d in available_dossiers]
    if not rows:
        raise ValueError("No dossiers available")
    return [Cell(dossier=d, model=m) for d in rows for m in cfg.MODELS]


def assign_cell(k: int, available_dossiers: list[str]) -> Cell:
    """Map forecast number k (0 .. len(grid)-1) to a cell."""
    return grid(available_dossiers)[k]
