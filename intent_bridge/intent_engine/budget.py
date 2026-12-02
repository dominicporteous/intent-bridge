"""Cooperative limits for pure, synchronous planning work."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Event
from time import monotonic


class PlanningBudgetExceeded(TimeoutError):
    """Planning must stop without committing state or executing a plan."""


@dataclass(slots=True)
class PlanningBudget:
    deadline: float
    cancelled: Event = field(default_factory=Event)

    def check(self) -> None:
        if self.cancelled.is_set() or monotonic() >= self.deadline:
            raise PlanningBudgetExceeded("Deterministic planning budget exhausted")

    @contextmanager
    def activate(self) -> Iterator[None]:
        token = _active_budget.set(self)
        try:
            self.check()
            yield
            self.check()
        finally:
            _active_budget.reset(token)


_active_budget: ContextVar[PlanningBudget | None] = ContextVar("planning_budget", default=None)


def check_planning_budget() -> None:
    if (budget := _active_budget.get()) is not None:
        budget.check()
