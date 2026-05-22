"""
CricketLens — Pydantic models.

Section 2 of the Session 5 tutorial: "Pydantic on every trust boundary."
Every piece of data that crosses an LLM boundary, a tool boundary, or the
public API of this package is a BaseModel. That gives us validation, coercion,
JSON Schema generation (for tool definitions), and JSON round-tripping for free.

The same class is used three ways throughout the codebase:
  1. .model_json_schema()  -> the schema the LLM sees in its tool list
  2. .model_validate(raw)  -> validate whatever the LLM hands back
  3. .model_dump_json()    -> serialize a run for logging / replay
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# --------------------------------------------------------------------------- #
# Reasoning-type tagging (Future-Now Rule 3)                                   #
# --------------------------------------------------------------------------- #
class ReasoningType(str, Enum):
    """Tag every step with the kind of reasoning it used.

    This is meta-reasoning AND a logging feature: once steps are typed you get
    free analytics like "most failures happen during ENTITY_LOOKUP steps".
    """

    ENTITY_LOOKUP = "entity_lookup"
    ARITHMETIC = "arithmetic"
    LOGICAL = "logical"
    PLANNING = "planning"
    FALLBACK = "fallback"
    VERIFICATION = "verification"


Format = Literal["t20", "odi", "test"]


# --------------------------------------------------------------------------- #
# Domain data — the "facts" tools return                                       #
# --------------------------------------------------------------------------- #
class PlayerStats(BaseModel):
    """Recent batting form for one player in one format.

    Crosses the tool -> agent boundary, so it is validated. Numeric ranges are
    bounded so a corrupt dataset row (or hallucinated value) is caught at
    construction rather than three steps later.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Canonical player name")
    team: str = Field(description="International team / country")
    role: str = Field(description="Primary role, e.g. 'Top-order batter'")
    fmt: Format = Field(description="Match format these stats describe")
    matches: int = Field(ge=1, le=1000, description="Matches in the format")
    runs: int = Field(ge=0, le=60000, description="Career runs in the format")
    average: float = Field(ge=0, le=200, description="Batting average")
    strike_rate: float = Field(ge=0, le=400, description="Batting strike rate")
    last5_scores: Optional[list[int]] = Field(
        default=None, max_length=10,
        description="Most recent innings scores (None when only career "
                    "aggregates are available, e.g. from the live API)",
    )
    source: str = Field(
        default="sample", description="Where the data came from: 'cricapi' or 'sample'"
    )

    @field_validator("last5_scores")
    @classmethod
    def _scores_non_negative(cls, v: Optional[list[int]]) -> Optional[list[int]]:
        if v is not None and any(s < 0 for s in v):
            raise ValueError("innings scores cannot be negative")
        return v


class FormScore(BaseModel):
    """Output of the compute_form_score tool (arithmetic stage)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    fmt: Format
    form_score: float = Field(
        ge=0, le=100, description="Composite 0-100 form index"
    )
    recent_average: float = Field(ge=0, description="Mean of last5_scores")
    consistency: float = Field(
        ge=0, le=1, description="1 - (stdev/mean) of recent scores, clamped"
    )
    components: dict[str, float] = Field(
        default_factory=dict, description="Sub-scores that fed the composite"
    )


class ComparisonResult(BaseModel):
    """Output of compare_players — the head-to-head logical stage."""

    model_config = ConfigDict(extra="forbid")

    fmt: Format
    winner: str = Field(description="Player with the higher form score")
    margin: float = Field(ge=0, description="Form-score gap between the two")
    ranking: list[str] = Field(
        min_length=2, description="Players ordered best -> worst by form score"
    )
    rationale: str = Field(description="One-line explanation of the ordering")


# --------------------------------------------------------------------------- #
# Structured final output (Rule 5: rigid final-answer format)                  #
# --------------------------------------------------------------------------- #
class Recommendation(BaseModel):
    """The agent's structured final answer."""

    model_config = ConfigDict(extra="forbid")

    pick: str = Field(description="Recommended player")
    fmt: Format
    confidence: float = Field(ge=0, le=1, description="Calibrated 0-1 confidence")
    reasons: list[str] = Field(
        min_length=1, max_length=6, description="Bullet reasons supporting the pick"
    )
    runner_up: Optional[str] = Field(
        default=None, description="Second choice, if any"
    )

    @model_validator(mode="after")
    def _pick_not_runner_up(self) -> "Recommendation":
        if self.runner_up is not None and self.runner_up == self.pick:
            raise ValueError("pick and runner_up must be different players")
        return self


# --------------------------------------------------------------------------- #
# Match-analysis models (the "turning points" task)                            #
# --------------------------------------------------------------------------- #
class BatterLine(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    runs: int = Field(ge=0)
    balls: int = Field(ge=0)
    fours: int = Field(ge=0, default=0)
    sixes: int = Field(ge=0, default=0)
    out: bool = True


class BowlerLine(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    overs: float = Field(ge=0)
    runs: int = Field(ge=0)
    wickets: int = Field(ge=0)
    economy: float = Field(ge=0, default=0.0)


class InningsSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    team: str
    runs: int = Field(ge=0)
    wickets: int = Field(ge=0, le=10)
    overs: float = Field(ge=0)
    top_batters: list[BatterLine] = Field(default_factory=list)
    top_bowlers: list[BowlerLine] = Field(default_factory=list)


class MatchSummary(BaseModel):
    """Compact, LLM-sized digest of a full scorecard."""
    model_config = ConfigDict(extra="forbid")
    match_id: str
    name: str
    venue: str = ""
    date: str = ""
    toss_winner: str = ""
    toss_choice: str = ""
    winner: str = ""
    result: str = ""
    innings: list[InningsSummary] = Field(default_factory=list)


class MatchAnalysis(BaseModel):
    """Structured final answer for the match-turning-points task."""
    model_config = ConfigDict(extra="forbid")
    match: str = Field(description="Match name / teams")
    result: str = Field(description="Who won and by how much")
    turning_points: list[str] = Field(
        min_length=1, max_length=6,
        description="The decisive moments, most important first",
    )
    player_of_moment: Optional[str] = Field(
        default=None, description="Single most impactful performer")
    summary: str = Field(description="One- or two-sentence narrative")


# --------------------------------------------------------------------------- #
# Verifier (Section 7 / Rule 2 vs verifier distinction)                        #
# --------------------------------------------------------------------------- #
class Verdict(BaseModel):
    """Structured judgment from a SEPARATE verifier pass.

    The verifier sees only the question + the inputs + the proposed answer,
    never the original chain of thought. That independence is what makes it
    catch errors the self-check inside the prompt rationalizes away.
    """

    model_config = ConfigDict(extra="forbid")

    correct: bool = Field(description="Does the recommendation follow from the data?")
    confidence: float = Field(ge=0, le=1)
    issues: list[str] = Field(
        default_factory=list, description="Specific problems found, if any"
    )
    reason: str = Field(description="One-line justification of the verdict")


# --------------------------------------------------------------------------- #
# Tool-call envelope + run trace (observability, Rule 1)                       #
# --------------------------------------------------------------------------- #
class ToolCall(BaseModel):
    """One tool invocation, recorded for the trace.

    Mirrors the JSON tool-call dialect from Rule 1:
        {"name": "...", "args": {...}}
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Tool name")
    args: dict[str, Any] = Field(default_factory=dict, description="Tool arguments")
    reasoning_type: ReasoningType = Field(
        description="What kind of reasoning this step performed"
    )
    ok: bool = Field(default=True, description="Did the tool succeed?")
    result: Optional[Any] = Field(default=None, description="Tool result or error")
    started_at: str = Field(default="", description="ISO timestamp")
    duration_ms: float = Field(default=0.0, ge=0)


class AgentTrace(BaseModel):
    """Full record of one agent run. Serialize -> store -> replay -> diff."""

    model_config = ConfigDict(extra="forbid")

    question: str
    prompt_version: str = Field(description="Which qualified-prompt version ran")
    task: str = Field(default="compare", description="'compare' or 'match'")
    steps: list[ToolCall] = Field(default_factory=list)
    recommendation: Optional[Recommendation] = None
    match_analysis: Optional[MatchAnalysis] = None
    answer_md: str = Field(default="", description="Human-readable final answer")
    verdict: Optional[Verdict] = None
    turns: int = Field(default=0, ge=0)
    wall_clock_ms: float = Field(default=0.0, ge=0)
    halted_reason: str = Field(
        default="",
        description="Why the loop stopped: 'final_answer', 'turn_limit', "
        "'timeout', 'fallback_depth', or 'error'",
    )
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
