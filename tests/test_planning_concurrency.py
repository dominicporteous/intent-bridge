import asyncio
import re
from difflib import SequenceMatcher
from threading import Event
from time import monotonic

import httpx
import pytest

from intent_bridge.application import create_app
from intent_bridge.config import ConfigurationError, load_settings
from intent_bridge.core.text import contains_word_phrase
from intent_bridge.core.voice import FunctionVoiceRoute, VoiceActionPipeline, VoiceRequest
from intent_bridge.intent_engine.budget import PlanningBudget, PlanningBudgetExceeded
from intent_bridge.intent_engine.models import (
    CatalogSnapshot,
    IntentPlan,
    OhfIntentCall,
    PlannedIntent,
)
from intent_bridge.intent_engine.natural_language import _fuzzy_phrase
from intent_bridge.intent_engine.route import ConversationalDeterministicVoiceRoute


class Engine:
    def __init__(self):
        self.started = Event()
        self.release = Event()
        self.planned = []
        self.executed = []

    def catalog_snapshot(self):
        return CatalogSnapshot()

    def plan(self, request):
        self.planned.append(request.text)
        if request.text == "slow":
            self.started.set()
            assert self.release.wait(3), "test worker was not released"
        return IntentPlan(
            steps=(
                PlannedIntent(
                    OhfIntentCall("HassTurnOff", {"entity_id": "light.office"}),
                    ("light.office",),
                ),
            ),
            response="Handled.",
        )

    async def execute_plan(self, request, plan):
        self.executed.append(request.text)
        return plan.response


async def fallback(_request):
    return "Fallback."


def pipeline(route):
    return VoiceActionPipeline((route, FunctionVoiceRoute("llm", fallback)))


async def drain(route):
    await asyncio.gather(*route._planning_jobs, return_exceptions=True)
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_blocked_planning_keeps_health_and_other_conversations_responsive():
    engine = Engine()
    route = ConversationalDeterministicVoiceRoute(engine, planning_timeout_seconds=2)
    app = create_app(pipeline(route))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        slow = asyncio.create_task(route.handle(VoiceRequest("slow", "one")))
        try:
            assert await asyncio.to_thread(engine.started.wait, 1)
            assert not slow.done()
            health = await asyncio.wait_for(client.get("/health"), 0.5)
            assert health.status_code == 200
            assert await asyncio.wait_for(route.handle(VoiceRequest("fast", "two")), 0.5) == (
                "Handled."
            )
            assert not slow.done()
        finally:
            engine.release.set()
            await slow
        assert engine.executed == ["fast", "slow"]


@pytest.mark.asyncio
async def test_timeout_discards_state_and_action_and_keeps_slot_until_worker_stops():
    engine = Engine()
    route = ConversationalDeterministicVoiceRoute(
        engine, planning_timeout_seconds=0.05, max_concurrent_plans=1
    )
    try:
        result = await pipeline(route).handle(VoiceRequest("slow", "one"))
        assert result.route == "llm"
        assert "timed out" in str(result.failures[0].error)
        assert len(route._planning_jobs) == 1
        assert engine.executed == []
        assert route._sessions["one"][0].state.focus is None

        result = await pipeline(route).handle(VoiceRequest("fast", "two"))
        assert result.route == "llm"
        assert "busy" in str(result.failures[0].error)
        assert engine.planned == ["slow"]
    finally:
        engine.release.set()
        await drain(route)
    assert engine.executed == []
    assert route._sessions["one"][0].state.focus is None
    assert await route.handle(VoiceRequest("fast", "two")) == "Handled."


@pytest.mark.asyncio
async def test_request_cancellation_cannot_commit_late_state_or_execute_an_action():
    engine = Engine()
    route = ConversationalDeterministicVoiceRoute(engine)
    task = asyncio.create_task(route.handle(VoiceRequest("slow", "one")))
    try:
        assert await asyncio.to_thread(engine.started.wait, 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(route._planning_jobs) == 1
    finally:
        engine.release.set()
        await drain(route)
    assert engine.executed == []
    assert route._sessions["one"][0].state.focus is None


@pytest.mark.asyncio
async def test_same_conversation_serializes_execution_and_following_turn():
    executing = asyncio.Event()
    release = asyncio.Event()

    class OrderedEngine(Engine):
        async def execute_plan(self, request, plan):
            if request.text == "first":
                executing.set()
                await release.wait()
            return await super().execute_plan(request, plan)

    engine = OrderedEngine()
    route = ConversationalDeterministicVoiceRoute(engine)
    first = asyncio.create_task(route.handle(VoiceRequest("first", "one")))
    await asyncio.wait_for(executing.wait(), 1)
    second = asyncio.create_task(route.handle(VoiceRequest("second", "one")))
    try:
        await asyncio.sleep(0.01)
        assert engine.planned == ["first"]
        assert not second.done()
    finally:
        release.set()
        await asyncio.gather(first, second)
    assert engine.planned == ["first", "second"]
    assert engine.executed == ["first", "second"]


@pytest.mark.asyncio
async def test_zero_budget_delegates_without_starting_work():
    engine = Engine()
    route = ConversationalDeterministicVoiceRoute(engine, planning_timeout_seconds=0)
    assert (await pipeline(route).handle(VoiceRequest("fast", "one"))).route == "llm"
    assert engine.planned == []
    with pytest.raises(ValueError, match="at least 1"):
        ConversationalDeterministicVoiceRoute(engine, max_concurrent_plans=0)


def test_fuzzy_matching_obeys_and_resets_cooperative_budget():
    with pytest.raises(PlanningBudgetExceeded), PlanningBudget(monotonic() - 1).activate():
        _fuzzy_phrase("offce light", "office light")
    budget = PlanningBudget(monotonic() + 5)
    with budget.activate():
        budget.cancelled.set()
        with pytest.raises(PlanningBudgetExceeded):
            _fuzzy_phrase("offce light", "office light")
        budget.cancelled.clear()
    assert _fuzzy_phrase("offce light", "office light")


@pytest.mark.parametrize("phrase", ["office light", "bedroom ceiling", "network router"])
@pytest.mark.parametrize(
    "text",
    ["turn off the offce light", "bedroom ceilling", "network router", "a long unrelated sentence"],
)
def test_fuzzy_quick_checks_preserve_the_existing_matching_threshold(text, phrase):
    words, phrase_words = text.split(), phrase.split()
    expected = any(
        SequenceMatcher(None, phrase, " ".join(words[index : index + size])).ratio() >= 0.9
        for size in range(max(1, len(phrase_words) - 1), len(phrase_words) + 2)
        for index in range(len(words) - size + 1)
    )
    assert _fuzzy_phrase(text, phrase) == expected


def test_planning_limit_configuration_defaults_and_validation():
    settings = load_settings({})
    assert settings.deterministic.timeout_seconds == 10
    assert settings.deterministic.max_concurrent_plans == 2
    with pytest.raises(ConfigurationError):
        load_settings({"INTENT_BRIDGE_DETERMINISTIC_MAX_CONCURRENT_PLANS": "0"})


@pytest.mark.parametrize("phrase", ["office light", "a.b", "light", "é", "1"])
@pytest.mark.parametrize(
    "text", ["office light", "office lights", "xoffice light", "light_light", "light,light", "a.b", "aXb", "éé é!", "1.1 1"]
)
def test_literal_phrase_matching_preserves_regex_word_boundaries(text, phrase):
    expected = bool(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text))
    assert contains_word_phrase(text, phrase) == expected


def test_empty_phrase_is_not_a_catalog_match():
    assert not contains_word_phrase("anything", "")
