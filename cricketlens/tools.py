"""
CricketLens — tool functions (the MCP-server equivalent).

Each tool is an ordinary async Python function with a Pydantic-typed contract.
In the tutorial these would live behind FastMCP (mcp_server.py); here they are
local so the project is self-contained. The agent never parses free-form text
out of these — every tool returns a validated model (or raises ToolError).

Tools intentionally do ONE thing each, so the agent has to plan a sequence and
manage dependencies between them (Section 9): stats -> form score -> compare.
"""

from __future__ import annotations

import asyncio
import os
import statistics
from typing import Any

from .data import PLAYERS, resolve_player_key
from .models import ComparisonResult, FormScore, PlayerStats


class ToolError(Exception):
    """Raised when a tool cannot fulfil a request. Triggers the fallback path."""


def _use_real_api() -> bool:
    """Use live data when a key is present and sample-only mode isn't forced."""
    return bool(os.environ.get("CRICAPI_KEY")) and \
        os.environ.get("CRICKETLENS_SAMPLE_ONLY") != "1"


async def _sample_player_stats(name: str, fmt: str) -> PlayerStats:
    await asyncio.sleep(0.15)  # pretend this is a real API round-trip
    key = resolve_player_key(name)
    if key is None:
        raise ToolError(f"unknown player: {name!r}")
    player = PLAYERS[key]
    if fmt not in player["stats"]:
        raise ToolError(f"no {fmt!r} stats for {player['name']}")
    s = player["stats"][fmt]
    return PlayerStats(
        name=player["name"], team=player["team"], role=player["role"],
        fmt=fmt,  # type: ignore[arg-type]
        matches=s["matches"], runs=s["runs"], average=s["average"],
        strike_rate=s["strike_rate"], last5_scores=s["last5_scores"],
        source="sample",
    )


# --------------------------------------------------------------------------- #
# Tool 1 — entity lookup: fetch a player's batting stats                       #
# --------------------------------------------------------------------------- #
async def get_player_stats(name: str, fmt: str) -> PlayerStats:
    """Fetch batting stats for `name` in `fmt` (odi|t20|test).

    Uses the live cricketdata.org API when CRICAPI_KEY is set (real career
    aggregates, cached to disk); otherwise reads the bundled sample dataset.
    Raises ToolError for unknown players/formats so the agent can fall back.
    """
    fmt = fmt.lower()
    if _use_real_api():
        from . import cricapi
        try:
            # urllib is blocking; run it off the event loop so parallel
            # fetches still overlap on the network.
            return await asyncio.to_thread(cricapi.get_real_player_stats, name, fmt)
        except cricapi.CricApiNotFound as e:
            raise ToolError(str(e)) from e
        except cricapi.CricApiError as e:
            raise ToolError(f"cricket API unavailable: {e}") from e
    return await _sample_player_stats(name, fmt)


# --------------------------------------------------------------------------- #
# Tool 2 — arithmetic: compute a composite form score                          #
# --------------------------------------------------------------------------- #
def _strike_rate_ceiling(fmt: str) -> float:
    return {"t20": 160.0, "odi": 110.0, "test": 70.0}.get(fmt, 110.0)


async def compute_form_score(stats: dict[str, Any]) -> FormScore:
    """Turn raw PlayerStats into a 0-100 form index.

    Composite = 45% recent scoring + 30% career average + 25% strike rate,
    each normalized, then nudged by consistency. Pure arithmetic, deterministic.
    """
    ps = PlayerStats.model_validate(stats)  # validate the boundary

    if ps.last5_scores:
        # Sample data: we have recent innings -> use them.
        recent_avg = statistics.fmean(ps.last5_scores)
        if len(ps.last5_scores) > 1 and recent_avg > 0:
            cv = statistics.pstdev(ps.last5_scores) / recent_avg
            consistency = max(0.0, min(1.0, 1.0 - cv))
        else:
            consistency = 0.5
    else:
        # Live API: only career aggregates available. Use the career average as
        # the "recent" proxy and a neutral consistency (we can't measure variance).
        recent_avg = ps.average
        consistency = 0.5

    recent_component = min(100.0, (recent_avg / 80.0) * 100.0)   # ~80 = elite knock avg
    average_component = min(100.0, (ps.average / 60.0) * 100.0)  # ~60 = elite avg
    sr_component = min(100.0, (ps.strike_rate / _strike_rate_ceiling(ps.fmt)) * 100.0)

    base = 0.45 * recent_component + 0.30 * average_component + 0.25 * sr_component
    # consistency nudges +/- up to 5 points
    form = max(0.0, min(100.0, base + (consistency - 0.5) * 10.0))

    return FormScore(
        name=ps.name,
        fmt=ps.fmt,
        form_score=round(form, 1),
        recent_average=round(recent_avg, 1),
        consistency=round(consistency, 2),
        components={
            "recent": round(recent_component, 1),
            "average": round(average_component, 1),
            "strike_rate": round(sr_component, 1),
        },
    )


# --------------------------------------------------------------------------- #
# Tool 3 — logical: compare players by form score                              #
# --------------------------------------------------------------------------- #
async def compare_players(form_scores: list[dict[str, Any]]) -> ComparisonResult:
    """Rank players by form score and name a winner. Logical/relational step."""
    if len(form_scores) < 2:
        raise ToolError("need at least two players to compare")
    scores = [FormScore.model_validate(f) for f in form_scores]
    fmts = {s.fmt for s in scores}
    if len(fmts) != 1:
        raise ToolError(f"cannot compare across formats: {fmts}")
    ordered = sorted(scores, key=lambda s: s.form_score, reverse=True)
    winner, second = ordered[0], ordered[1]
    margin = round(winner.form_score - second.form_score, 1)
    return ComparisonResult(
        fmt=ordered[0].fmt,
        winner=winner.name,
        margin=margin,
        ranking=[s.name for s in ordered],
        rationale=(
            f"{winner.name} leads with a form index of {winner.form_score} "
            f"vs {second.name}'s {second.form_score} (gap {margin})."
        ),
    )


# --------------------------------------------------------------------------- #
# Tool 4 — fallback (Future-Now Rule 4)                                        #
# --------------------------------------------------------------------------- #
async def fallback_reasoning(step: str, detail: str = "") -> dict[str, str]:
    """Last-resort reasoning when a tool fails or the verifier disagrees.

    Returns a structured note rather than silently failing. The agent bounds how
    deep this can recurse (max_fallback_depth) so it can never hang.
    """
    return {
        "step": step,
        "detail": detail,
        "note": "handled via fallback_reasoning; result is best-effort, not tool-backed",
    }


# --------------------------------------------------------------------------- #
# Match-analysis tools (turning points) — live data only                       #
# --------------------------------------------------------------------------- #
async def find_ipl_match(team1: str, team2: str, season: int | None = None):
    """Find the most recent completed IPL match between two teams."""
    if not os.environ.get("CRICAPI_KEY"):
        raise ToolError("match analysis needs a live CRICAPI_KEY (no sample data)")
    from . import cricapi
    try:
        return await asyncio.to_thread(cricapi.find_ipl_match, team1, team2, season)
    except cricapi.CricApiNotFound as e:
        raise ToolError(str(e)) from e
    except cricapi.CricApiError as e:
        raise ToolError(f"cricket API unavailable: {e}") from e


async def get_match_scorecard(match_id: str):
    """Fetch a compact MatchSummary (innings, top batters/bowlers, result)."""
    if not os.environ.get("CRICAPI_KEY"):
        raise ToolError("match analysis needs a live CRICAPI_KEY (no sample data)")
    from . import cricapi
    try:
        return await asyncio.to_thread(cricapi.get_match_summary, match_id)
    except cricapi.CricApiError as e:
        raise ToolError(f"cricket API unavailable: {e}") from e


# Registry: name -> callable. Used to build tool schemas + dispatch.
TOOLS = {
    "get_player_stats": get_player_stats,
    "compute_form_score": compute_form_score,
    "compare_players": compare_players,
    "find_ipl_match": find_ipl_match,
    "get_match_scorecard": get_match_scorecard,
    "fallback_reasoning": fallback_reasoning,
}
