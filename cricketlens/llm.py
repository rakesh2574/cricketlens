"""
CricketLens — real LLM brain (native tool calling via the Anthropic API).

This is the production path, used automatically when ANTHROPIC_API_KEY is set
(see main.py). It implements the SAME `propose()` contract as OfflineBrain, so
the agent loop in agent.py is unchanged — that's the Session 5 point: swap the
brain, keep the loop and the tools.

It demonstrates Section 11's "native tool use, delete your parsers": the model
returns a structured `tool_use` block, not a Thought/Action/Observation string
we have to regex. Tool schemas are generated from our Pydantic models via
model_json_schema() (Rule 1 / Section 2: one class -> tool schema + validator).

Requires:  pip install anthropic   (or: uv add anthropic)
"""

from __future__ import annotations

import json
import os
from typing import Any

from .agent import ProposedCall, RunState, Step
from .models import ReasoningType
from .prompts import QUALIFIED_PROMPT

# Tool schemas shown to the model. Kept explicit + minimal so the model picks
# the right tool; arg validation still happens server-side in our tools.
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "get_player_stats",
        "description": "Fetch recent batting form for a player in a format (odi|t20|test).",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Player name"},
                "fmt": {"type": "string", "enum": ["odi", "t20", "test"]},
            },
            "required": ["name", "fmt"],
        },
    },
    {
        "name": "compute_form_score",
        "description": ("Compute a 0-100 form index for ONE player you already "
                        "fetched. Pass only the player's name — the system looks "
                        "up the stats it returned earlier. Do NOT pass stat numbers."),
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Player name"}},
            "required": ["name"],
        },
    },
    {
        "name": "compare_players",
        "description": ("Rank players by their computed form scores and name the "
                        "winner. Pass the list of player names — the system looks "
                        "up the form scores. Do NOT pass score numbers."),
        "input_schema": {
            "type": "object",
            "properties": {
                "names": {"type": "array", "items": {"type": "string"},
                          "description": "Names of players to compare (>=2)"}
            },
            "required": ["names"],
        },
    },
    {
        "name": "fallback_reasoning",
        "description": "Fallback when a tool fails or verification disagrees. Never invents stats.",
        "input_schema": {
            "type": "object",
            "properties": {
                "step": {"type": "string"},
                "detail": {"type": "string"},
            },
            "required": ["step"],
        },
    },
]

# Tools for the match-analysis (turning points) task.
MATCH_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "find_ipl_match",
        "description": "Find the most recent completed IPL match between two teams.",
        "input_schema": {
            "type": "object",
            "properties": {
                "team1": {"type": "string"},
                "team2": {"type": "string"},
                "season": {"type": "integer", "description": "IPL year, optional"},
            },
            "required": ["team1", "team2"],
        },
    },
    {
        "name": "get_match_scorecard",
        "description": ("Fetch a compact scorecard (innings totals, top batters, "
                        "top bowlers, toss, winner) for a match id."),
        "input_schema": {
            "type": "object",
            "properties": {"match_id": {"type": "string"}},
            "required": ["match_id"],
        },
    },
    {
        "name": "fallback_reasoning",
        "description": "Fallback when a tool fails. Never invents scores.",
        "input_schema": {
            "type": "object",
            "properties": {"step": {"type": "string"}, "detail": {"type": "string"}},
            "required": ["step"],
        },
    },
]

_RT = {
    "get_player_stats": ReasoningType.ENTITY_LOOKUP,
    "compute_form_score": ReasoningType.ARITHMETIC,
    "compare_players": ReasoningType.LOGICAL,
    "find_ipl_match": ReasoningType.ENTITY_LOOKUP,
    "get_match_scorecard": ReasoningType.ENTITY_LOOKUP,
    "fallback_reasoning": ReasoningType.FALLBACK,
}


class AnthropicBrain:
    """Native tool-calling brain. Maintains its own message history."""

    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        try:
            import anthropic  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "anthropic SDK not installed. Run: uv add anthropic"
            ) from e
        from anthropic import Anthropic

        self.client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.model = model
        self.messages: list[dict[str, Any]] = []
        self._seeded = False

    async def propose(self, question: str, state: RunState) -> Step:  # noqa: ARG002
        if not self._seeded:
            self.messages.append({"role": "user", "content": question})
            self._seeded = True

        resp = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=QUALIFIED_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=self.messages,
        )
        self.messages.append({"role": "assistant", "content": resp.content})

        tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
        if tool_uses:
            # Pre-stage tool_result placeholders; the loop fills real results back
            # via a follow-up user turn we append in `record_results`.
            self._pending_ids = [tu.id for tu in tool_uses]
            return Step(calls=[
                ProposedCall(
                    name=tu.name,
                    args=dict(tu.input),
                    reasoning_type=_RT.get(tu.name, ReasoningType.PLANNING),
                )
                for tu in tool_uses
            ])

        # No tool calls -> expect a FINAL_ANSWER JSON in the text.
        text = "".join(getattr(b, "text", "") for b in resp.content)
        return Step(final=_extract_final(text))

    def record_results(self, results: list[dict[str, Any]]) -> None:
        """Feed tool results back to the model as a tool_result user turn."""
        content = [
            {"type": "tool_result", "tool_use_id": tid, "content": json.dumps(r)}
            for tid, r in zip(getattr(self, "_pending_ids", []), results)
        ]
        if content:
            self.messages.append({"role": "user", "content": content})


def _openai_tools(schemas: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Wrap tool schemas in OpenAI's function-tool envelope."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in (schemas if schemas is not None else TOOL_SCHEMAS)
    ]


class OpenAIBrain:
    """GPT-4o-mini brain using OpenAI native function calling.

    Implements the SAME propose()/record_results() contract as OfflineBrain and
    AnthropicBrain, so cricketlens/agent.py is unchanged (Session 5: swap the
    brain, keep the loop). Reads the qualified prompt as the system message.

    Requires:  pip install openai   (or: uv add openai)
    """

    def __init__(self, model: str | None = None, task: str = "compare") -> None:
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("openai SDK not installed. Run: uv add openai") from e
        from .prompts import MATCH_PROMPT
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.task = task
        schemas = MATCH_TOOL_SCHEMAS if task == "match" else TOOL_SCHEMAS
        system = MATCH_PROMPT if task == "match" else QUALIFIED_PROMPT
        self.tools = _openai_tools(schemas)
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        self._seeded = False
        self._pending: list[Any] = []

    async def propose(self, question: str, state: "RunState") -> Step:  # noqa: ARG002,F821
        if not self._seeded:
            self.messages.append({"role": "user", "content": question})
            self._seeded = True

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            tools=self.tools,
            tool_choice="auto",
            temperature=0,
        )
        msg = resp.choices[0].message
        # Record the assistant turn (with any tool_calls) for the next round.
        self.messages.append(msg.model_dump(exclude_none=True))

        if msg.tool_calls:
            self._pending = msg.tool_calls
            calls = []
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                calls.append(ProposedCall(
                    name=tc.function.name,
                    args=args,
                    reasoning_type=_RT.get(tc.function.name, ReasoningType.PLANNING),
                ))
            return Step(calls=calls)

        return Step(final=_extract_final(msg.content or ""))

    def record_results(self, results: list[dict[str, Any]]) -> None:
        """Feed tool results back as OpenAI 'tool' role messages."""
        for tc, r in zip(self._pending, results):
            self.messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(r),
            })
        self._pending = []


def _extract_final(text: str) -> dict[str, Any]:
    """Pull the JSON object out of a 'FINAL_ANSWER: {...}' line."""
    marker = "FINAL_ANSWER:"
    idx = text.find(marker)
    blob = text[idx + len(marker):] if idx >= 0 else text
    start, end = blob.find("{"), blob.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(blob[start:end + 1])
        except json.JSONDecodeError:
            pass
    return {"pick": "unknown", "fmt": "odi", "confidence": 0.0,
            "reasons": ["model did not return parseable FINAL_ANSWER"], "runner_up": None}
