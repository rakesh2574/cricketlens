"""
CricketLens — the agent loop.

Implements the Session 5 "new agent" shape:
  - ReAct loop: propose tool calls -> dispatch -> observe -> repeat (Section 7)
  - Parallel dispatch of independent calls (Section 7 / Section 11)
        NOTE: the tutorial uses asyncio.TaskGroup (Python 3.11+). We target 3.10
        here, so we use asyncio.gather, which is the equivalent idiom. A one-line
        swap to TaskGroup is all that's needed on 3.11+.
  - Pydantic on every boundary: ToolCall / AgentTrace / Recommendation / Verdict
  - A SEPARATE verifier pass with structured Verdict output (Section 7)
  - THREE independent bounds (Rule 10): wall-clock timeout, turn-count limit,
    fallback-depth limit

Two brains are provided so the project runs with OR without an API key:
  - OfflineBrain    : deterministic, mirrors the qualified prompt's PLAN. Used for
                      reproducible demo traces and tests. No network.
  - AnthropicBrain  : real native tool-calling via the Anthropic API, used when
                      ANTHROPIC_API_KEY is set. (Drop-in; same Step contract.)

The verifier is deterministic-and-independent in offline mode: it recomputes the
correct winner from the fetched form scores, never looking at the brain's
reasoning. That independence is the whole point (Section 7).
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from .models import (
    AgentTrace,
    ComparisonResult,
    FormScore,
    MatchAnalysis,
    MatchSummary,
    PlayerStats,
    Recommendation,
    ReasoningType,
    ToolCall,
    Verdict,
)
from .prompts import PROMPT_VERSION
from .tools import TOOLS, ToolError

# Callback invoked after each tool/verifier step so a UI (e.g. Streamlit) can
# render the agent's actions live, as they happen.
from typing import Callable

OnStep = Optional[Callable[[ToolCall, "AgentTrace"], None]]


# --------------------------------------------------------------------------- #
# The "Step" a brain proposes each turn: either tool calls or a final answer    #
# --------------------------------------------------------------------------- #
@dataclass
class ProposedCall:
    name: str
    args: dict[str, Any]
    reasoning_type: ReasoningType


@dataclass
class Step:
    calls: list[ProposedCall] = field(default_factory=list)
    final: Optional[dict[str, Any]] = None  # raw dict -> validated to Recommendation


class Brain(Protocol):
    async def propose(self, question: str, state: "RunState") -> Step: ...


# --------------------------------------------------------------------------- #
# Shared run state the loop accumulates (explicit state mgmt — Section 9)       #
# --------------------------------------------------------------------------- #
@dataclass
class RunState:
    fmt: str = "odi"
    players: list[str] = field(default_factory=list)
    stats: dict[str, PlayerStats] = field(default_factory=dict)       # name -> stats
    form: dict[str, FormScore] = field(default_factory=dict)          # name -> score
    comparison: Optional[ComparisonResult] = None
    failures: list[str] = field(default_factory=list)                 # players we couldn't fetch
    fallbacks_used: int = 0
    # --- match task ---
    teams: list[str] = field(default_factory=list)
    season: Optional[int] = None
    match_id: Optional[str] = None
    match_name: str = ""
    match_summary: Optional[MatchSummary] = None


# --------------------------------------------------------------------------- #
# Question parsing (entity-lookup precursor)                                   #
# --------------------------------------------------------------------------- #
from .data import ALIASES, resolve_player_key  # noqa: E402

_FMT_RE = re.compile(r"\b(odis?|t20s?|tests?)\b", re.I)
# Full-name candidates: two or more capitalized words ("Virat Kohli").
_NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
# Capitalized words that start sentences/clauses but are never player names.
_STOPWORDS = {"compare", "should", "pick", "who", "which", "will", "can",
              "would", "is", "the", "for", "in", "between", "and", "or",
              "i", "shall", "let", "lets"}


def _strip_lead_stopwords(name: str) -> str:
    parts = name.split()
    while len(parts) > 2 and parts[0].lower() in _STOPWORDS:
        parts.pop(0)
    return " ".join(parts)


def parse_question(question: str) -> tuple[str, list[str]]:
    """Extract the requested format and the player names from the question.

    Names come from two sources, in order of appearance:
      - capitalized multi-word proper nouns ("Virat Kohli", "Sachin Tendulkar")
        — these may be unknown (e.g. not in the dataset), and that's deliberate:
        the agent will try to fetch them and fall back when they fail.
      - single-word known aliases ("kohli", "babar").
    De-duplicated by resolved dataset key (or lowercased string if unresolved).
    """
    m = _FMT_RE.search(question)
    raw_fmt = (m.group(1).lower() if m else "odi")
    fmt = {"odi": "odi", "odis": "odi", "t20": "t20", "t20s": "t20",
           "test": "test", "tests": "test"}.get(raw_fmt, "odi")

    # ordered candidates with their position so we keep question order
    candidates: list[tuple[int, str]] = [
        (m2.start(), _strip_lead_stopwords(m2.group(0)))
        for m2 in _NAME_RE.finditer(question)
    ]
    lower = question.lower()
    for alias in ALIASES:
        idx = re.search(rf"\b{re.escape(alias)}\b", lower)
        if idx:
            candidates.append((idx.start(), alias))
    candidates.sort(key=lambda t: t[0])

    players: list[str] = []
    seen: set[str] = set()
    for _, cand in candidates:
        key = resolve_player_key(cand)
        dedupe_key = key if key else cand.lower()
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        # use canonical dataset name when known, else the raw candidate
        from .data import PLAYERS
        players.append(PLAYERS[key]["name"] if key else cand)
    return fmt, players


# --------------------------------------------------------------------------- #
# Match-question parsing + task routing                                        #
# --------------------------------------------------------------------------- #
from .cricapi import TEAM_ALIASES  # noqa: E402

_MATCH_HINTS = ("turning point", "match", "scorecard", "innings", "won",
                "beat", "chase", "result", "highlight", "ipl")


def classify_question(question: str) -> str:
    """Route to 'match' (turning points for an IPL game) or 'compare' (players)."""
    q = question.lower()
    teams = _detect_teams(question)
    has_match_word = any(h in q for h in _MATCH_HINTS)
    # Two teams + a match-y word -> match analysis.
    if len(teams) >= 2 and has_match_word:
        return "match"
    if "turning point" in q:
        return "match"
    return "compare"


def _detect_teams(question: str) -> list[str]:
    """Find IPL team mentions, in order, de-duped by canonical franchise key."""
    q = question.lower()
    found: list[tuple[int, str]] = []
    seen: set[str] = set()
    # match longer aliases first ("chennai super kings" before "chennai")
    for alias in sorted(TEAM_ALIASES, key=len, reverse=True):
        idx = q.find(alias)
        if idx >= 0:
            canon = TEAM_ALIASES[alias]
            if canon not in seen:
                seen.add(canon)
                found.append((idx, alias))
    found.sort(key=lambda t: t[0])
    return [a for _, a in found]


def parse_match_question(question: str) -> tuple[list[str], Optional[int]]:
    """Extract two team names and an optional season year."""
    teams = _detect_teams(question)[:2]
    yr = re.search(r"\b(20\d{2})\b", question)
    season = int(yr.group(1)) if yr else None
    return teams, season


# --------------------------------------------------------------------------- #
# Offline match brain: deterministic find -> scorecard -> turning points        #
# --------------------------------------------------------------------------- #
class OfflineMatchBrain:
    """Deterministic match-analysis brain (no LLM). Derives turning points from
    the scorecard so the match task works even without an OpenAI key."""

    async def propose(self, question: str, state: RunState) -> Step:
        if state.match_id is None and not state.failures:
            if len(state.teams) < 2:
                return Step(calls=[ProposedCall(
                    "fallback_reasoning",
                    {"step": "find_ipl_match", "detail": "need two team names"},
                    ReasoningType.FALLBACK)])
            return Step(calls=[ProposedCall(
                "find_ipl_match",
                {"team1": state.teams[0], "team2": state.teams[1],
                 "season": state.season},
                ReasoningType.ENTITY_LOOKUP)])
        if state.match_id and state.match_summary is None:
            return Step(calls=[ProposedCall(
                "get_match_scorecard", {"match_id": state.match_id},
                ReasoningType.ENTITY_LOOKUP)])
        return Step(final=_derive_match_analysis(state.match_summary))


def _derive_match_analysis(ms: Optional[MatchSummary]) -> dict[str, Any]:
    """Build a MatchAnalysis dict deterministically from a MatchSummary."""
    if ms is None:
        return {"match": "unknown", "result": "unknown",
                "turning_points": ["No scorecard available."],
                "player_of_moment": None, "summary": "Could not analyse the match."}
    points: list[str] = []
    best_bat = None
    best_bowl = None
    for inn in ms.innings:
        if inn.top_batters:
            b = inn.top_batters[0]
            points.append(f"{b.name} top-scored for {inn.team} with {b.runs}"
                          f"({b.balls}, {b.fours}x4 {b.sixes}x6).")
            if best_bat is None or b.runs > best_bat[1]:
                best_bat = (b.name, b.runs)
        if inn.top_bowlers:
            bw = inn.top_bowlers[0]
            if bw.wickets > 0:
                points.append(f"{bw.name} struck with {bw.wickets}-{bw.runs} "
                              f"to peg back {inn.team}'s opponents.")
                if best_bowl is None or bw.wickets > best_bowl[1]:
                    best_bowl = (bw.name, bw.wickets)
    if len(ms.innings) == 2:
        a, b = ms.innings
        points.insert(0, f"{a.team} posted {a.runs}/{a.wickets}; "
                         f"{b.team} replied {b.runs}/{b.wickets}.")
    pom = best_bat[0] if best_bat else (best_bowl[0] if best_bowl else None)
    return {
        "match": ms.name or "IPL match",
        "result": ms.result or (f"{ms.winner} won" if ms.winner else "result unknown"),
        "turning_points": points[:6] or ["Even contest; no single decisive moment."],
        "player_of_moment": pom,
        "summary": (f"{ms.result}. " if ms.result else "")
                   + (f"Player of the moment: {pom}." if pom else ""),
    }


# --------------------------------------------------------------------------- #
# Offline brain: mirrors the qualified prompt's PLAN deterministically          #
# --------------------------------------------------------------------------- #
class OfflineBrain:
    """Deterministic stand-in for the LLM. Follows the qualified-prompt PLAN.

    If `buggy=True`, it deliberately picks the LOWEST-form player so we can
    demonstrate the verifier catching a wrong answer (and the fallback re-run).
    """

    def __init__(self, buggy: bool = False) -> None:
        self.buggy = buggy

    async def propose(self, question: str, state: RunState) -> Step:
        # 1. Fetch stats for any player we don't have yet (parallel-eligible).
        pending = [
            p for p in state.players
            if p not in state.stats and p not in state.failures
        ]
        if pending:
            return Step(calls=[
                ProposedCall("get_player_stats",
                             {"name": p, "fmt": state.fmt},
                             ReasoningType.ENTITY_LOOKUP)
                for p in pending
            ])

        # 1b. A lookup failed -> fallback (Rule 4), don't invent stats.
        if state.failures and state.fallbacks_used == 0:
            return Step(calls=[
                ProposedCall("fallback_reasoning",
                             {"step": "get_player_stats",
                              "detail": f"could not fetch: {', '.join(state.failures)}"},
                             ReasoningType.FALLBACK)
            ])

        # 2. Compute form scores for players we have stats but no score (parallel).
        #    Pass only the NAME — the loop resolves the stored stats object.
        need_form = [n for n in state.stats if n not in state.form]
        if need_form:
            return Step(calls=[
                ProposedCall("compute_form_score", {"name": n},
                             ReasoningType.ARITHMETIC)
                for n in need_form
            ])

        # 3. Compare once we have >=2 form scores and no comparison yet.
        if state.comparison is None and len(state.form) >= 2:
            return Step(calls=[
                ProposedCall("compare_players",
                             {"names": list(state.form.keys())},
                             ReasoningType.LOGICAL)
            ])

        # 4. Final answer.
        return Step(final=self._final(state))

    def _final(self, state: RunState) -> dict[str, Any]:
        # Degraded case: no completed comparison -> best-effort pick (shared helper).
        if state.comparison is None:
            deg = degraded_recommendation(state)
            if deg is not None:
                return deg
            return {"pick": "unknown", "fmt": state.fmt, "confidence": 0.0,
                    "reasons": ["No player data could be retrieved."], "runner_up": None}

        ranking = state.comparison.ranking
        # buggy brain picks the WORST player to trigger the verifier
        pick = ranking[-1] if self.buggy else ranking[0]
        runner = ranking[0] if self.buggy else (ranking[1] if len(ranking) > 1 else None)
        pf = state.form[pick]
        return {
            "pick": pick, "fmt": state.fmt, "confidence": 0.82,
            "reasons": [
                f"{pick} has a form index of {pf.form_score} "
                f"(recent avg {pf.recent_average}, consistency {pf.consistency}).",
                state.comparison.rationale,
            ],
            "runner_up": runner,
        }


# --------------------------------------------------------------------------- #
# Verifier: independent recomputation -> structured Verdict (Section 7)         #
# --------------------------------------------------------------------------- #
def verify(state: RunState, rec: Recommendation) -> Verdict:
    """Recompute the correct pick from fetched form scores, ignore the brain's
    reasoning entirely, and judge the recommendation."""
    if not state.form:
        return Verdict(correct=False, confidence=0.9,
                       issues=["no form scores available to verify against"],
                       reason="cannot verify a pick with no data")
    ranked = sorted(state.form.values(), key=lambda f: f.form_score, reverse=True)
    true_best = ranked[0].name
    issues: list[str] = []
    if rec.pick != true_best and len(state.form) >= 2:
        issues.append(
            f"pick '{rec.pick}' is not the highest-form player; '{true_best}' "
            f"leads at {ranked[0].form_score}"
        )
    if rec.runner_up is not None and rec.runner_up == rec.pick:
        issues.append("runner_up equals pick")
    correct = len(issues) == 0
    return Verdict(
        correct=correct,
        confidence=0.95 if correct else 0.9,
        issues=issues,
        reason=("recommendation matches the highest fetched form score"
                if correct else "recommendation contradicts the fetched form scores"),
    )


# --------------------------------------------------------------------------- #
# Degraded answer — used when the loop halts WITHOUT a clean final answer       #
# (timeout / turn-limit / fallback-depth). We never return "nothing" if we have #
# at least one player's data: we return a best-effort, lower-confidence pick.    #
# --------------------------------------------------------------------------- #
def degraded_recommendation(state: "RunState") -> Optional[dict[str, Any]]:
    # Best case: a comparison actually completed -> give a proper answer even if
    # the model never emitted FINAL_ANSWER (e.g. it dithered on near-ties).
    if state.comparison is not None and state.form:
        ranking = state.comparison.ranking
        pick = ranking[0]
        pf = state.form.get(pick)
        score = f" (form index {pf.form_score})" if pf else ""
        return {
            "pick": pick, "fmt": state.fmt, "confidence": 0.8,
            "reasons": [
                f"{pick} ranks highest{score}.",
                state.comparison.rationale,
            ],
            "runner_up": ranking[1] if len(ranking) > 1 else None,
        }
    if not state.form:
        return None
    ranked = sorted(state.form.values(), key=lambda f: f.form_score, reverse=True)
    best = ranked[0]
    if len(ranked) >= 2:
        return {
            "pick": best.name, "fmt": state.fmt, "confidence": 0.6,
            "reasons": [
                f"{best.name} has the highest available form index ({best.form_score}).",
                "Returned before a clean comparison completed — partial/best-effort result.",
            ],
            "runner_up": ranked[1].name,
        }
    note = (f"Could not fetch: {', '.join(state.failures)}."
            if state.failures else "Only one player could be resolved.")
    return {
        "pick": best.name, "fmt": state.fmt, "confidence": 0.4,
        "reasons": [
            f"Only {best.name} had retrievable {state.fmt.upper()} data "
            f"(form index {best.form_score}).",
            f"{note} Comparison incomplete.",
        ],
        "runner_up": None,
    }


# --------------------------------------------------------------------------- #
# The loop                                                                      #
# --------------------------------------------------------------------------- #
def _already_failed(state: "RunState", name: str) -> bool:
    """True if this player was already attempted and failed this run."""
    if name in state.failures:
        return True
    key = resolve_player_key(name)
    return bool(key) and any(resolve_player_key(f) == key for f in state.failures)


def _match_name(store: dict, name: str):
    """Look up a stored player by exact, case-insensitive, or resolved-key match."""
    if name in store:
        return store[name]
    low = name.lower().strip()
    for k, v in store.items():
        if k.lower() == low:
            return v
    key = resolve_player_key(name)
    if key:
        for k, v in store.items():
            if resolve_player_key(k) == key:
                return v
    return None


def _resolve_args(call: ProposedCall, state: "RunState") -> dict[str, Any]:
    """Map lightweight LLM args (player NAMES) to the heavy objects the core
    tools need, pulling them from run state. This is the key robustness fix:
    the model passes short strings, not big JSON blobs it tends to corrupt.
    """
    if call.name == "compute_form_score":
        if "stats" in call.args:           # back-compat: full object passed
            return call.args
        nm = call.args.get("name") or call.args.get("player") or ""
        ps = _match_name(state.stats, nm)
        if ps is None:
            raise ToolError(
                f"no fetched stats for {nm!r}; call get_player_stats first"
            )
        return {"stats": ps.model_dump()}

    if call.name == "compare_players":
        if "form_scores" in call.args:     # back-compat
            return call.args
        names = call.args.get("names") or call.args.get("players")
        if names:
            scores = [s for s in (_match_name(state.form, n) for n in names)
                      if s is not None]
        else:
            scores = list(state.form.values())
        if len(scores) < 2:
            raise ToolError("need >=2 computed form scores to compare")
        return {"form_scores": [s.model_dump() for s in scores]}

    return call.args


async def _dispatch(call: ProposedCall) -> ToolCall:
    """Execute one tool call, timing it, capturing success/failure."""
    started = time.time()
    rec = ToolCall(
        name=call.name, args=call.args, reasoning_type=call.reasoning_type,
        started_at=str(round(started, 3)),
    )
    try:
        fn = TOOLS[call.name]
        result = await fn(**call.args)
        rec.ok = True
        rec.result = result.model_dump() if hasattr(result, "model_dump") else result
    except ToolError as e:
        rec.ok = False
        rec.result = {"error": str(e)}
    except Exception as e:  # defensive: never let a tool crash the loop
        rec.ok = False
        rec.result = {"error": f"{type(e).__name__}: {e}"}
    rec.duration_ms = round((time.time() - started) * 1000, 1)
    return rec


def _absorb(state: RunState, rec: ToolCall) -> None:
    """Fold a completed tool call's result back into shared state."""
    if rec.name == "get_player_stats":
        if rec.ok:
            ps = PlayerStats.model_validate(rec.result)
            state.stats[ps.name] = ps
        else:
            # mark the requested player as failed so we stop retrying it
            failed = rec.args.get("name", "?")
            if failed not in state.failures:
                state.failures.append(failed)
    elif rec.name == "compute_form_score" and rec.ok:
        fs = FormScore.model_validate(rec.result)
        state.form[fs.name] = fs
    elif rec.name == "compare_players" and rec.ok:
        state.comparison = ComparisonResult.model_validate(rec.result)
    elif rec.name == "find_ipl_match":
        if rec.ok:
            state.match_id = rec.result.get("match_id")
            state.match_name = rec.result.get("name", "")
        else:
            state.failures.append("find_ipl_match")
    elif rec.name == "get_match_scorecard" and rec.ok:
        state.match_summary = MatchSummary.model_validate(rec.result)
    elif rec.name == "fallback_reasoning":
        state.fallbacks_used += 1


def verify_match(state: RunState, analysis: MatchAnalysis) -> Verdict:
    """Independent check that the match analysis is grounded in the scorecard."""
    ms = state.match_summary
    issues: list[str] = []
    if not analysis.turning_points:
        issues.append("no turning points identified")
    if ms and ms.winner and ms.winner.lower() not in (
            analysis.result + " " + analysis.summary).lower():
        issues.append(f"stated result does not mention the winner ({ms.winner})")
    correct = len(issues) == 0
    return Verdict(
        correct=correct, confidence=0.9 if correct else 0.8, issues=issues,
        reason=("analysis is consistent with the scorecard" if correct
                else "analysis is not grounded in the scorecard"))


def _answer_md_compare(rec: Recommendation) -> str:
    lines = [f"**Pick: {rec.pick}**  (confidence {rec.confidence})"]
    if rec.runner_up:
        lines.append(f"Runner-up: {rec.runner_up}")
    lines += [f"- {r}" for r in rec.reasons]
    return "\n".join(lines)


def _answer_md_match(a: MatchAnalysis) -> str:
    lines = [f"**{a.match}**", f"_{a.result}_", "", "**Turning points:**"]
    lines += [f"{i}. {tp}" for i, tp in enumerate(a.turning_points, 1)]
    if a.player_of_moment:
        lines += ["", f"**Player of the moment:** {a.player_of_moment}"]
    if a.summary:
        lines += ["", a.summary]
    return "\n".join(lines)


async def run(
    question: str,
    brain: Optional[Brain] = None,
    *,
    task: Optional[str] = None,
    on_step: OnStep = None,
    max_turns: int = 8,
    timeout_s: float = 30.0,
    max_fallback_depth: int = 2,
) -> AgentTrace:
    """Run CricketLens end-to-end and return a fully populated AgentTrace.

    `task` is auto-detected ('compare' players vs 'match' turning points) unless
    given. `on_step(tool_call, trace)` is called after each step so a UI can
    render the agent's actions live.

    Three independent bounds (Rule 10): turn-count, wall-clock, fallback-depth.
    """
    task = task or classify_question(question)
    if brain is None:
        brain = OfflineMatchBrain() if task == "match" else OfflineBrain()

    if task == "match":
        teams, season = parse_match_question(question)
        state = RunState(teams=teams, season=season)
    else:
        fmt, players = parse_question(question)
        state = RunState(fmt=fmt, players=players)

    trace = AgentTrace(question=question, prompt_version=PROMPT_VERSION, task=task)
    t0 = time.time()
    halted = ""

    def _emit(rec: ToolCall) -> None:
        trace.steps.append(rec)
        if on_step:
            try:
                on_step(rec, trace)
            except Exception:
                pass  # never let a UI callback break the run

    def _verifier_step(verdict: Verdict) -> None:
        trace.verdict = verdict
        _emit(ToolCall(name="verifier", args={"prompt": "VERIFIER_PROMPT"},
                       reasoning_type=ReasoningType.VERIFICATION,
                       ok=True, result=verdict.model_dump()))

    for turn in range(1, max_turns + 1):
        trace.turns = turn
        if time.time() - t0 > timeout_s:
            halted = "timeout"
            break
        if state.fallbacks_used > max_fallback_depth:
            halted = "fallback_depth"
            break

        step = await brain.propose(question, state)

        # ---------------- final answer ---------------- #
        if step.final is not None:
            if task == "match":
                try:
                    analysis = MatchAnalysis.model_validate(step.final)
                except Exception as e:
                    halted = "error"
                    trace.halted_reason = f"invalid final answer: {e}"
                    break
                trace.match_analysis = analysis
                trace.answer_md = _answer_md_match(analysis)
                _verifier_step(verify_match(state, analysis))
                halted = "final_answer"
                break

            # ---- compare task ----
            try:
                rec = Recommendation.model_validate(step.final)
            except Exception as e:
                halted = "error"
                trace.halted_reason = f"invalid final answer: {e}"
                break
            trace.recommendation = rec
            verdict = verify(state, rec)
            _verifier_step(verdict)

            if verdict.correct or state.fallbacks_used >= max_fallback_depth \
                    or not state.form:
                trace.answer_md = _answer_md_compare(rec)
                halted = "final_answer"
                break

            # verifier rejected -> fallback re-run with corrected pick (Rule 4)
            fb = await _dispatch(ProposedCall(
                "fallback_reasoning",
                {"step": "verifier_rejected",
                 "detail": "; ".join(verdict.issues) or "verifier disagreed"},
                ReasoningType.FALLBACK))
            _emit(fb)
            _absorb(state, fb)
            ranked = sorted(state.form.values(), key=lambda f: f.form_score, reverse=True)
            corrected = {
                "pick": ranked[0].name, "fmt": state.fmt, "confidence": 0.78,
                "reasons": [
                    f"Corrected after verification: {ranked[0].name} has the highest "
                    f"form index ({ranked[0].form_score}).",
                    f"Original pick was rejected — {verdict.reason}.",
                ],
                "runner_up": ranked[1].name if len(ranked) > 1 else None,
            }
            rec2 = Recommendation.model_validate(corrected)
            trace.recommendation = rec2
            trace.answer_md = _answer_md_compare(rec2)
            trace.verdict = verify(state, rec2)
            halted = "final_answer"
            break

        # ---------------- dispatch tool calls in PARALLEL ---------------- #
        async def _dispatch_guarded(c: ProposedCall) -> ToolCall:
            if c.name == "get_player_stats" and _already_failed(
                state, str(c.args.get("name", ""))
            ):
                return ToolCall(
                    name=c.name, args=c.args, reasoning_type=c.reasoning_type,
                    ok=False,
                    result={"error": f"already failed earlier this run: "
                                      f"{c.args.get('name')!r}; not retried"})
            try:
                resolved = _resolve_args(c, state)
            except ToolError as e:
                return ToolCall(name=c.name, args=c.args,
                                reasoning_type=c.reasoning_type, ok=False,
                                result={"error": str(e)})
            rec = await _dispatch(ProposedCall(c.name, resolved, c.reasoning_type))
            rec.args = c.args
            return rec

        results = await asyncio.gather(*[_dispatch_guarded(c) for c in step.calls])
        for rec in results:
            _emit(rec)
            _absorb(state, rec)
        if hasattr(brain, "record_results"):
            brain.record_results([r.result for r in results])  # type: ignore[attr-defined]

        # Stall guard (compare): comparison done but model keeps calling fallback.
        if (task == "compare" and state.comparison is not None
                and all(c.name == "fallback_reasoning" for c in step.calls)):
            halted = "final_answer"
            break
        # Stall guard (match): scorecard fetched but model keeps calling fallback.
        if (task == "match" and state.match_summary is not None
                and all(c.name == "fallback_reasoning" for c in step.calls)):
            halted = "final_answer"
            break
    else:
        halted = "turn_limit"

    trace.halted_reason = trace.halted_reason or halted

    # Never return empty-handed.
    if task == "match" and trace.match_analysis is None and state.match_summary:
        analysis = MatchAnalysis.model_validate(_derive_match_analysis(state.match_summary))
        trace.match_analysis = analysis
        trace.answer_md = _answer_md_match(analysis)
        _verifier_step(verify_match(state, analysis))
    elif task == "compare" and trace.recommendation is None:
        deg = degraded_recommendation(state)
        if deg is not None:
            rec = Recommendation.model_validate(deg)
            trace.recommendation = rec
            trace.answer_md = _answer_md_compare(rec)
            _verifier_step(verify(state, rec))

    trace.wall_clock_ms = round((time.time() - t0) * 1000, 1)
    return trace


# --------------------------------------------------------------------------- #
# Convenience sync wrapper                                                       #
# --------------------------------------------------------------------------- #
def run_sync(question: str, **kwargs: Any) -> AgentTrace:
    return asyncio.run(run(question, **kwargs))
