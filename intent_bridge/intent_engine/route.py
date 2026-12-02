"""Voice-route adapter for the deterministic intent engine."""

from __future__ import annotations

import asyncio
import logging
from copy import deepcopy
from dataclasses import dataclass, replace
from time import monotonic
from typing import Protocol

from intent_bridge.core.voice import (
    RouteDeclined,
    RouteDeclinedWithFallback,
    VoiceRequest,
)
from intent_bridge.intent_engine.budget import PlanningBudget
from intent_bridge.intent_engine.models import CatalogSnapshot, IntentPlan
from intent_bridge.intent_engine.supplemental import DialogueState, PlanningSession

LOGGER = logging.getLogger(__name__)


class IntentRequestHandler(Protocol):
    async def handle(self, request: VoiceRequest) -> str: ...


class ConversationalIntentHandler(IntentRequestHandler, Protocol):
    def plan(self, request: VoiceRequest) -> IntentPlan: ...

    def catalog_snapshot(self) -> CatalogSnapshot: ...

    async def execute_plan(self, request: VoiceRequest, plan: IntentPlan) -> str: ...


@dataclass(slots=True)
class _ConversationPlanner:
    engine: ConversationalIntentHandler
    request: VoiceRequest

    def plan(
        self,
        text: str,
        catalog: CatalogSnapshot,
        origin_context: dict[str, object] | None = None,
    ) -> IntentPlan:
        request = replace(self.request, text=text, origin_context=origin_context)
        plan_with_catalog = getattr(self.engine, "plan_with_catalog", None)
        if callable(plan_with_catalog):
            return plan_with_catalog(request, catalog)
        # Retain compatibility with injected test/extension engines that only
        # expose the original ``plan(request)`` protocol.
        return self.engine.plan(request)


@dataclass(frozen=True, slots=True)
class DeterministicVoiceRoute:
    engine: IntentRequestHandler
    name: str = "ohf-hassil"

    async def handle(self, request: VoiceRequest) -> str:
        return await self.engine.handle(request)


class ConversationalDeterministicVoiceRoute:
    """Retain deterministic dialogue state per production conversation."""

    name = "ohf-hassil"

    def __init__(
        self,
        engine: ConversationalIntentHandler,
        *,
        ambiguous_target_fallback_enabled: bool = False,
        planning_timeout_seconds: float = 10.0,
        max_concurrent_plans: int = 2,
        ambiguity_response: str = (
            "I found more than one possible target. Please be more specific."
        ),
    ) -> None:
        self._engine = engine
        self._ambiguous_target_fallback_enabled = ambiguous_target_fallback_enabled
        self._ambiguity_response = ambiguity_response
        self._planning_timeout_seconds = planning_timeout_seconds
        if max_concurrent_plans < 1:
            raise ValueError("max_concurrent_plans must be at least 1")
        self._max_concurrent_plans = max_concurrent_plans
        self._sessions: dict[str, tuple[PlanningSession, _ConversationPlanner]] = {}
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._planning_jobs: set[asyncio.Task[tuple[IntentPlan, DialogueState]]] = set()

    async def handle(self, request: VoiceRequest) -> str:
        lock = self._session_locks.setdefault(request.conversation_key, asyncio.Lock())
        # Serialize turns within one conversation, including execution. Other
        # conversations and HTTP health checks never wait on this lock.
        async with lock:
            return await self._handle_locked(request)

    def _plan(
        self, request: VoiceRequest, state: DialogueState, catalog: CatalogSnapshot,
        budget: PlanningBudget,
    ) -> tuple[IntentPlan, DialogueState]:
        with budget.activate():
            # A cancelled/timed-out worker owns only private dialogue state.
            # Its late result cannot change a later turn or execute an action.
            worker = PlanningSession(_ConversationPlanner(self._engine, request), deepcopy(state))
            plan = worker.plan(request.text, catalog, request.origin_context)
            return plan, worker.state

    def _retire_job(self, task: asyncio.Task[tuple[IntentPlan, DialogueState]]) -> None:
        self._planning_jobs.discard(task)
        if not task.cancelled():
            task.exception()  # Retrieve failures even when the caller has gone away.

    async def _handle_locked(self, request: VoiceRequest) -> str:
        if self._planning_timeout_seconds <= 0:
            raise RouteDeclined("Deterministic planning has no time budget")
        if len(self._planning_jobs) >= self._max_concurrent_plans:
            raise RouteDeclined("Deterministic planner busy; delegating to fallback")
        stored = self._sessions.get(request.conversation_key)
        if stored is None:
            planner = _ConversationPlanner(self._engine, request)
            session = PlanningSession(planner)
            self._sessions[request.conversation_key] = (session, planner)
            LOGGER.info(
                "DETERMINISTIC ROUTE session_created conversation=%r text=%r",
                request.conversation_key,
                request.text,
            )
        else:
            session, planner = stored
            planner.request = request
            LOGGER.info(
                "DETERMINISTIC ROUTE session_reused conversation=%r text=%r pending=%s "
                "focus=%s",
                request.conversation_key,
                request.text,
                session.state.pending.candidate_entity_ids if session.state.pending else (),
                session.state.focus.entity_set if session.state.focus else (),
            )
        budget = PlanningBudget(monotonic() + self._planning_timeout_seconds)
        # Capture on the event loop: the provider normally returns a published
        # immutable snapshot, but its startup fallback reads the live HA cache.
        catalog = self._engine.catalog_snapshot()
        task = asyncio.create_task(
            asyncio.to_thread(self._plan, request, session.state, catalog, budget)
        )
        self._planning_jobs.add(task)
        task.add_done_callback(self._retire_job)
        try:
            # Shield the worker task so it continues occupying its admission
            # slot until it actually stops. Timing out must not create an
            # unbounded queue of still-running executor jobs.
            plan, next_state = await asyncio.wait_for(
                asyncio.shield(task), timeout=self._planning_timeout_seconds
            )
            budget.check()
        except TimeoutError as exc:
            budget.cancelled.set()
            raise RouteDeclined("Deterministic planning timed out; delegating to fallback") from exc
        except asyncio.CancelledError:
            budget.cancelled.set()
            raise
        session.state = next_state
        LOGGER.info(
            "DETERMINISTIC ROUTE planned conversation=%r text=%r steps=%s response=%r",
            request.conversation_key,
            request.text,
            tuple(
                {
                    "intent": step.call.intent_name,
                    "entity_ids": step.entity_ids,
                    "data": dict(step.call.data),
                }
                for step in plan.steps
            ),
            plan.response,
        )
        if (
            self._ambiguous_target_fallback_enabled
            and plan.response == self._ambiguity_response
        ):
            pending = session.state.pending
            LOGGER.info(
                "DETERMINISTIC ROUTE deferring ambiguity to fallback conversation=%r "
                "text=%r candidates=%s",
                request.conversation_key,
                request.text,
                pending.candidate_entity_ids if pending else (),
            )
            raise RouteDeclinedWithFallback(
                plan.response,
                on_alternative_success=lambda: session.dismiss_pending(pending),
            )
        return await self._engine.execute_plan(request, plan)


__all__ = [
    "ConversationalDeterministicVoiceRoute",
    "DeterministicVoiceRoute",
    "IntentRequestHandler",
]
