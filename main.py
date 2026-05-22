"""
CricketLens CLI.

Usage:
    uv run main.py "Should I pick Virat Kohli or Babar Azam for ODIs?"
    uv run main.py                       # runs the built-in demo question
    uv run main.py --demo                # runs all three scenario traces

If ANTHROPIC_API_KEY is set, the real native-tool-calling brain is used.
Otherwise CricketLens falls back to the deterministic OfflineBrain so it always
runs with zero external dependencies.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from cricketlens.agent import (
    OfflineBrain,
    OfflineMatchBrain,
    classify_question,
    run,
)
from cricketlens.models import AgentTrace


def _load_dotenv() -> None:
    """Minimal .env loader (no external dependency)."""
    env_path = Path(__file__).with_name(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


_load_dotenv()


def _pick_brain(task: str):
    if os.environ.get("OPENAI_API_KEY"):
        try:
            from cricketlens.llm import OpenAIBrain
            b = OpenAIBrain(task=task)
            print(f"[brain] OpenAIBrain (model={b.model}, task={task})\n")
            return b
        except Exception as e:  # pragma: no cover
            print(f"[brain] OpenAIBrain unavailable ({e}); using offline brain\n")
    print(f"[brain] no OPENAI_API_KEY; deterministic offline brain (task={task})\n")
    return OfflineMatchBrain() if task == "match" else OfflineBrain()


def _print_trace(trace: AgentTrace) -> None:
    print(f"Q: {trace.question}")
    print(f"task: {trace.task}  prompt_version: {trace.prompt_version}\n")
    for i, s in enumerate(trace.steps, 1):
        status = "ok" if s.ok else "FAIL"
        head = f"  [{i}] {s.name} ({s.reasoning_type.value}) [{status}]"
        if s.name in ("get_player_stats", "find_ipl_match", "get_match_scorecard",
                      "fallback_reasoning", "verifier"):
            head += f"  args={s.args}"
        print(head)
        if not s.ok:
            print(f"        -> {s.result}")
        elif s.name == "compute_form_score":
            r = s.result
            print(f"        -> {r['name']}: form_score={r['form_score']}")
        elif s.name == "compare_players":
            print(f"        -> winner={s.result['winner']} ranking={s.result['ranking']}")
        elif s.name == "find_ipl_match":
            print(f"        -> {s.result.get('name')}")
        elif s.name == "get_match_scorecard":
            print(f"        -> {s.result.get('winner')} | {s.result.get('result')}")
        elif s.name == "verifier":
            v = s.result
            print(f"        -> correct={v['correct']} issues={v['issues']}")
    print()
    if trace.answer_md:
        print("FINAL_ANSWER:")
        print(trace.answer_md)
    if trace.verdict:
        print(f"\nVERDICT: correct={trace.verdict.correct}  reason={trace.verdict.reason}")
    print(f"\nturns={trace.turns}  wall_clock_ms={trace.wall_clock_ms}  "
          f"halted={trace.halted_reason}")
    print("=" * 70)


async def _demo() -> None:
    # The demo scenarios are designed around the bundled sample dataset (e.g.
    # "Sachin Tendulkar" must fail to show the fallback path), so force sample
    # mode even if a CRICAPI_KEY is present.
    os.environ["CRICKETLENS_SAMPLE_ONLY"] = "1"
    scenarios = [
        ("HAPPY PATH",
         "Should I pick Virat Kohli or Babar Azam for ODIs?", OfflineBrain()),
        ("TOOL FAILURE -> FALLBACK",
         "Compare Joe Root or Sachin Tendulkar in tests", OfflineBrain()),
        ("VERIFIER-REJECTED -> RE-RUN",
         "Rohit Sharma or Kane Williamson for T20?", OfflineBrain(buggy=True)),
    ]
    for label, q, brain in scenarios:
        print(f"\n### SCENARIO: {label}")
        trace = await run(q, brain=brain)
        _print_trace(trace)


async def _one(question: str) -> None:
    task = classify_question(question)
    trace = await run(question, brain=_pick_brain(task), task=task)
    _print_trace(trace)


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "--demo":
        asyncio.run(_demo())
        return
    question = (args[0] if args
                else "Should I pick Virat Kohli or Babar Azam for ODIs?")
    asyncio.run(_one(question))


if __name__ == "__main__":
    main()
