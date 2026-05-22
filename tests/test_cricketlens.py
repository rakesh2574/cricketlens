"""Smoke tests for CricketLens — models, tools, and the offline agent loop."""

import asyncio

import pytest
from pydantic import ValidationError

from cricketlens.agent import OfflineBrain, parse_question, run, verify, RunState
from cricketlens.models import FormScore, PlayerStats, Recommendation
from cricketlens.tools import ToolError, compute_form_score, get_player_stats


# ----------------------------- models ------------------------------------- #
def test_recommendation_rejects_pick_equals_runner_up():
    with pytest.raises(ValidationError):
        Recommendation(pick="A", fmt="odi", confidence=0.5, reasons=["x"], runner_up="A")


def test_playerstats_bounds_validate():
    with pytest.raises(ValidationError):
        PlayerStats(name="X", team="Y", role="z", fmt="odi", matches=1, runs=0,
                    average=999, strike_rate=90, last5_scores=[1])  # average > 200


# ----------------------------- tools -------------------------------------- #
@pytest.mark.asyncio
async def test_get_player_stats_resolves_alias():
    ps = await get_player_stats("kohli", "odi")
    assert ps.name == "Virat Kohli"
    assert ps.fmt == "odi"


@pytest.mark.asyncio
async def test_get_player_stats_unknown_raises():
    with pytest.raises(ToolError):
        await get_player_stats("Some Nobody", "odi")


@pytest.mark.asyncio
async def test_form_score_is_bounded_and_deterministic():
    ps = await get_player_stats("Babar Azam", "t20")
    a = await compute_form_score(ps.model_dump())
    b = await compute_form_score(ps.model_dump())
    assert 0 <= a.form_score <= 100
    assert a.form_score == b.form_score  # deterministic


# --------------------------- parsing -------------------------------------- #
def test_parse_question_extracts_players_and_format():
    fmt, players = parse_question("Should I pick Virat Kohli or Babar Azam for ODIs?")
    assert fmt == "odi"
    assert len(players) == 2


# --------------------------- agent loop ----------------------------------- #
@pytest.mark.asyncio
async def test_happy_path_picks_higher_form_and_verifies():
    trace = await run("Virat Kohli or Babar Azam for ODIs?")
    assert trace.recommendation is not None
    assert trace.verdict is not None
    assert trace.verdict.correct is True
    assert trace.halted_reason == "final_answer"
    # parallel fetch -> 2 stat calls recorded
    assert sum(1 for s in trace.steps if s.name == "get_player_stats") == 2


@pytest.mark.asyncio
async def test_tool_failure_routes_to_fallback():
    trace = await run("Compare Joe Root or Sachin Tendulkar in tests")
    names = [s.name for s in trace.steps]
    assert "fallback_reasoning" in names
    # one player was unfetchable -> still returns a (degraded) recommendation
    assert trace.recommendation is not None


@pytest.mark.asyncio
async def test_verifier_catches_buggy_pick_and_reruns():
    trace = await run("Rohit Sharma or Kane Williamson for T20?",
                      brain=OfflineBrain(buggy=True))
    # a verifier step ran and a fallback re-run corrected the answer
    assert any(s.name == "verifier" for s in trace.steps)
    assert any(s.name == "fallback_reasoning" for s in trace.steps)
    assert trace.verdict is not None and trace.verdict.correct is True


@pytest.mark.asyncio
async def test_bounds_turn_limit_terminates():
    # max_turns=0 means the loop body never runs successfully -> turn_limit
    trace = await run("Virat Kohli or Babar Azam for ODIs?", max_turns=1)
    assert trace.turns <= 1


@pytest.mark.asyncio
async def test_halt_still_returns_degraded_answer():
    # Force a fallback-depth halt with a brain that keeps calling fallback, but
    # ensure we still get a (degraded) recommendation + verdict, never nothing.
    from cricketlens.agent import ProposedCall, Step
    from cricketlens.models import ReasoningType

    class FallbackLoopBrain:
        async def propose(self, question, state):
            if "Virat Kohli" not in state.stats and "Virat Kohli" not in state.failures:
                return Step(calls=[ProposedCall("get_player_stats",
                            {"name": "Virat Kohli", "fmt": "odi"},
                            ReasoningType.ENTITY_LOOKUP)])
            if "Virat Kohli" not in state.form:
                return Step(calls=[ProposedCall("compute_form_score",
                            {"stats": state.stats["Virat Kohli"].model_dump()},
                            ReasoningType.ARITHMETIC)])
            return Step(calls=[ProposedCall("fallback_reasoning",
                        {"step": "loop"}, ReasoningType.FALLBACK)])

    trace = await run("Virat Kohli or Nobody for ODIs?",
                      brain=FallbackLoopBrain(), max_fallback_depth=2)
    assert trace.halted_reason == "fallback_depth"
    assert trace.recommendation is not None          # the bug we fixed
    assert trace.recommendation.pick == "Virat Kohli"
    assert trace.verdict is not None


@pytest.mark.asyncio
async def test_already_failed_lookup_is_not_retried():
    from cricketlens.agent import ProposedCall, Step
    from cricketlens.models import ReasoningType

    class RetryBrain:
        def __init__(self):
            self.n = 0

        async def propose(self, question, state):
            self.n += 1
            if self.n <= 2:  # try the same unknown player twice
                return Step(calls=[ProposedCall("get_player_stats",
                            {"name": "Ghost Player", "fmt": "t20"},
                            ReasoningType.ENTITY_LOOKUP)])
            return Step(final={"pick": "unknown", "fmt": "t20", "confidence": 0.0,
                               "reasons": ["x"], "runner_up": None})

    trace = await run("Ghost Player for T20?", brain=RetryBrain())
    retries = [s for s in trace.steps if s.name == "get_player_stats" and not s.ok]
    # the second attempt is short-circuited with a 'not retried' note
    assert any("not retried" in str(s.result) for s in retries)


def test_question_routing():
    from cricketlens.agent import classify_question
    assert classify_question("Should I pick Kohli or Babar for ODIs?") == "compare"
    assert classify_question("turning points in CSK vs KKR last IPL match") == "match"
    assert classify_question("What were the turning points in MI vs RCB 2024?") == "match"


def test_parse_match_question_extracts_teams_and_season():
    from cricketlens.agent import parse_match_question
    teams, season = parse_match_question("turning points in CSK vs MI 2025")
    assert season == 2025
    assert len(teams) == 2


def test_derive_match_analysis_is_grounded():
    from cricketlens.agent import _derive_match_analysis, verify_match, RunState
    from cricketlens.models import (
        MatchSummary, InningsSummary, BatterLine, BowlerLine, MatchAnalysis,
    )
    ms = MatchSummary(
        match_id="x", name="A vs B", winner="A Team", result="A Team won by 5 wkts",
        innings=[
            InningsSummary(team="B Team", runs=170, wickets=7, overs=20.0,
                           top_batters=[BatterLine(name="Bat1", runs=60, balls=40)],
                           top_bowlers=[BowlerLine(name="Bowl1", overs=4, runs=20, wickets=3)]),
            InningsSummary(team="A Team", runs=171, wickets=5, overs=19.0,
                           top_batters=[BatterLine(name="Bat2", runs=80, balls=50)],
                           top_bowlers=[BowlerLine(name="Bowl2", overs=4, runs=25, wickets=2)]),
        ],
    )
    analysis = MatchAnalysis.model_validate(_derive_match_analysis(ms))
    assert analysis.turning_points
    state = RunState(match_summary=ms)
    v = verify_match(state, analysis)
    assert v.correct is True  # winner mentioned, turning points present


def test_verify_is_independent_of_brain():
    # construct a state with known form scores, verify a deliberately wrong pick
    state = RunState(fmt="odi", players=["A", "B"])
    state.form = {
        "A": FormScore(name="A", fmt="odi", form_score=80, recent_average=70,
                       consistency=0.8),
        "B": FormScore(name="B", fmt="odi", form_score=50, recent_average=40,
                       consistency=0.6),
    }
    wrong = Recommendation(pick="B", fmt="odi", confidence=0.9, reasons=["x"])
    v = verify(state, wrong)
    assert v.correct is False and v.issues
