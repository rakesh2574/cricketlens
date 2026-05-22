# CricketLens 🏏

> A multi-step, tool-using cricket agent that reasons with **GPT-4o-mini**, fetches
> **live data from cricketdata.org**, verifies its own answers, and shows every
> step it takes — in the terminal or a **Streamlit** app. Built for EAG V3,
> Session 5 (*Planning and Reasoning with Language Models*).

CricketLens answers two kinds of cricket questions and plans a different tool
chain for each:

- **Player comparison** — *"Should I pick Virat Kohli or Babar Azam for ODIs?"*
  → fetch each player's stats, score their form, compare, recommend.
- **IPL turning points** — *"Turning points in the last IPL match between CSK and
  KKR in 2025?"* → find the match, pull its scorecard, surface the decisive moments.

Every run is a **ReAct loop with native tool calling, parallel dispatch, a
separate verifier, and three termination bounds**. The qualified prompt that
drives it was audited against the five **Future-Now Prompting Rules** and scored
9/9 on the assignment's evaluator rubric (see
[`prompt_qualification.md`](prompt_qualification.md)).

> 🎥 **Demo video:** _<add your YouTube link here>_
> 🏏 **Watch it think live:** `streamlit run streamlit_app.py`

---

## Why this qualifies (not a summarizer, not a price lookup)

CricketLens is genuinely multi-step with **real dependencies between steps**:

```
parse question
   │
   ▼
get_player_stats  (entity_lookup)   ← independent per player → run in PARALLEL
   │
   ▼
compute_form_score (arithmetic)     ← depends on each player's stats
   │
   ▼
compare_players   (logical)         ← depends on ALL form scores
   │
   ▼
FINAL_ANSWER  →  verifier (separate pass)  →  [reject?] → fallback re-run
```

That's goal decomposition + a dependency graph + state passed step-to-step
(Section 9), exactly what the assignment asks for.

---

## Quick start

```bash
# with uv (recommended — Section 1 of the tutorial)
uv run main.py                       # runs the default demo question
uv run main.py "Rohit Sharma or Kane Williamson for T20?"
uv run main.py --demo                # runs all 3 scenario traces

# or plain Python (only dependency is pydantic)
pip install pydantic
python main.py --demo
```

### Streamlit app (watch the agent think, live)

```bash
pip install streamlit openai pydantic     # or: uv add streamlit openai
streamlit run streamlit_app.py
```

Type any cricket question; the app auto-routes it (player comparison vs IPL
turning points) and **streams every tool call as it happens** — entity lookups,
arithmetic, comparison, match lookup, scorecard, fallbacks, and the verifier —
then shows the final answer, the verdict, and the raw `AgentTrace` JSON. This is
the same trace you'd see on the command prompt, rendered live in the browser.

Example questions:

- *Should I pick Virat Kohli or Babar Azam for ODIs?* → player-comparison task
- *Turning points in the last IPL match between CSK and KKR in 2025* → match task

### Run modes

| Keys present | Brain (does the reasoning) | Cricket data |
|---|---|---|
| none | `OfflineBrain` (deterministic) | bundled sample dataset |
| `OPENAI_API_KEY` | **`OpenAIBrain` — GPT-4o-mini, native tool calling** | sample dataset |
| `OPENAI_API_KEY` + `CRICAPI_KEY` | GPT-4o-mini | **live [cricketdata.org](https://cricketdata.org) stats** |

To run with the real LLM + real data:

```bash
cp .env.example .env          # then fill in OPENAI_API_KEY and CRICAPI_KEY
pip install openai            # or: uv add openai
python main.py "Should I pick Virat Kohli or Sanju Samson for ODIs?"
```

The agent loop and tools are **identical** across all three modes — only the
brain swaps (that's the Session 5 point: rewrite the brain, keep the loop and
the MCP-style tools). The deterministic `OfflineBrain` exists so the project
runs and tests pass with zero keys/network.

---

## The prompt audit (assignment steps 2 & 3)

The full before/after audit lives in **[`prompt_audit.md`](prompt_audit.md)**.
In short, the naive prompt violated **all five** Future-Now rules; the qualified
prompt (in [`cricketlens/prompts.py`](cricketlens/prompts.py),
version `cricketlens-qualified-v1`) fixes every one:

| Rule | Where it shows up in the qualified prompt / agent | ✓ |
|------|----------------------------------------------------|---|
| 1. JSON for function calls | `FUNCTION_CALL: {"name":...,"args":{...}}` contract | ✅ |
| 2. Internal self-check | "Before emitting FINAL_ANSWER, silently confirm…" | ✅ |
| 3. Call out reasoning type | mandatory `reasoning_type` on every call | ✅ |
| 4. Fallbacks for errors | `fallback_reasoning` tool + "don't retry >1" | ✅ |
| 5. Explicit reasoning + rigid format | PLAN section + "EXACTLY ONE line" output | ✅ |

The bounds Rule 10 asks for live in the **loop** (a prompt can't guarantee
termination): wall-clock timeout, turn-count limit, and fallback-depth limit —
three independent safeguards in [`cricketlens/agent.py`](cricketlens/agent.py).

---

## How it maps to Session 5

| Tutorial concept | Where it is in this repo |
|---|---|
| Pydantic on every boundary (§2) | [`models.py`](cricketlens/models.py): `PlayerStats`, `FormScore`, `ComparisonResult`, `Recommendation`, `Verdict`, `AgentTrace` |
| `model_json_schema()` → tool schemas (§2, Rule 1) | [`llm.py`](cricketlens/llm.py) `TOOL_SCHEMAS` |
| ReAct loop (§7) | `run()` in [`agent.py`](cricketlens/agent.py) |
| Parallel dispatch (§7, §11) | `asyncio.gather` over independent tool calls (TaskGroup on 3.11+) |
| Reasoning-type tagging (Rule 3) | `ReasoningType` enum on every `ToolCall` |
| Separate verifier w/ structured output (§7) | `verify()` → `Verdict`, independent of the brain's reasoning |
| Bounds: wall-clock + turns + fallback-depth (Rule 10) | `run(max_turns=, timeout_s=, max_fallback_depth=)` |
| `AgentTrace` for observability (§11) | every run serializes to JSON via `trace.model_dump_json()` |

---

## Live run — GPT-4o-mini + real cricketdata.org

Captured in **[`live_run.txt`](live_run.txt)**. GPT-4o-mini plans and drives every
tool call via native function-calling; the stats are real career ODI numbers
pulled live from cricketdata.org:

```
Q: Should I pick Virat Kohli or Sanju Samson for ODIs?
  [1] get_player_stats (entity_lookup) [ok]  Virat Kohli      ┐ fetched
  [2] get_player_stats (entity_lookup) [ok]  Sanju Samson     ┘ in parallel
  [3] compute_form_score (arithmetic) [ok]  Virat Kohli: 82.8
  [4] compute_form_score (arithmetic) [ok]  Sanju Samson: 82.9
  [5] compare_players  (logical)      [ok]  winner=Sanju Samson
  [6] fallback_reasoning (fallback)   [ok]  (model dithered on a near-tie)
  [7] verifier         (verification) [ok]  correct=True
FINAL_ANSWER: pick=Sanju Samson  confidence=0.8  runner_up=Virat Kohli
   - Sanju Samson ranks highest (form index 82.9).
   - Sanju Samson leads 82.9 vs Virat Kohli's 82.8 (gap 0.1).
VERDICT: correct=True        turns=4   halted=final_answer
```

Two production lessons this live run surfaced (both fixed in the loop, not the
prompt — exactly the session's point that you can't trust a small model to obey
instructions):

- **Pass references, not payloads.** GPT-4o-mini kept dropping fields when asked
  to copy whole stat objects between tools. Tools now take player *names*; the
  loop resolves the heavy objects from state (`_resolve_args`).
- **Always terminate with an answer.** When the model dithered on the near-tie
  and burned its fallback budget, a stall-guard + degraded-answer path still
  produced a correct, verified `FINAL_ANSWER` instead of returning nothing.

## Match turning-points task (live IPL data)

A second task type: ask for the turning points in an IPL game and the agent runs
a different tool chain — `find_ipl_match → get_match_scorecard → analyse` —
against live cricketdata.org data. Full trace in **[`match_run.txt`](match_run.txt)**:

```
Q: Turning points in the last IPL match between CSK and KKR in 2025?
  [1] find_ipl_match     (entity_lookup) [ok]  Kolkata Knight Riders vs Chennai Super Kings, 57th Match
  [2] get_match_scorecard(entity_lookup) [ok]  Chennai Super Kings won by 2 wkts
  [3] verifier           (verification)  [ok]  correct=True
ANSWER:
  - KKR posted 179/6; CSK replied 183/8.
  - Ajinkya Rahane top-scored for KKR with 48(33).
  - Noor Ahmad struck with 4-31.
  - Dewald Brevis top-scored for CSK with 52(25).  ← player of the moment
VERDICT: correct=True
```

The same `run()` loop, bounds, parallel dispatch, verifier and `on_step`
streaming serve both tasks — only the tools, prompt, and final-answer schema
change (`MatchAnalysis` instead of `Recommendation`).

## Sample run (deterministic, full reasoning trace)

Generated by `python main.py --demo`; full text in
**[`sample_run.txt`](sample_run.txt)**. Three scenarios — including the two
failure paths that separate a "demo" from "thinks in production":

### 1. Happy path
```
Q: Should I pick Virat Kohli or Babar Azam for ODIs?
  [1] get_player_stats (entity_lookup) [ok]  Virat Kohli
  [2] get_player_stats (entity_lookup) [ok]  Babar Azam        ← fetched in parallel
  [3] compute_form_score (arithmetic) [ok]  Virat Kohli: 88.3
  [4] compute_form_score (arithmetic) [ok]  Babar Azam: 76.7
  [5] compare_players  (logical)      [ok]  winner=Virat Kohli
  [6] verifier         (verification) [ok]  correct=True
FINAL_ANSWER: pick=Virat Kohli  confidence=0.82  runner_up=Babar Azam
VERDICT: correct=True
```

### 2. Tool failure → fallback (Rule 4)
```
Q: Compare Joe Root or Sachin Tendulkar in tests
  [1] get_player_stats (entity_lookup) [ok]    Joe Root
  [2] get_player_stats (entity_lookup) [FAIL]  Sachin Tendulkar → unknown player
  [3] fallback_reasoning (fallback)    [ok]    handled, no invented stats
  [4] compute_form_score (arithmetic)  [ok]    Joe Root: 92.6
  [5] verifier           (verification)[ok]    correct=True
FINAL_ANSWER: pick=Joe Root  confidence=0.4 (degraded — comparison incomplete)
```

### 3. Verifier-rejected → re-run (§7)
```
Q: Rohit Sharma or Kane Williamson for T20?   (brain deliberately picks the loser)
  [5] compare_players (logical)      [ok]    winner=Rohit Sharma (57.8)
  [6] verifier        (verification) [FAIL]  pick 'Kane Williamson' is NOT the leader
  [7] fallback_reasoning (fallback)  [ok]    correct the pick
FINAL_ANSWER: pick=Rohit Sharma  confidence=0.78   (corrected after verification)
VERDICT: correct=True
```

---

## Tests

```bash
uv run --with pytest --with pytest-asyncio pytest -q
# or: pip install pytest pytest-asyncio && pytest -q
```

`16 passed` — covers model validation, tool success/failure, question parsing
and routing, all three compare scenarios, the match-analysis derivation +
verifier, the turn-count bound, verifier independence, the no-retry guard, and
the always-return-an-answer guarantee.
See [`tests/test_cricketlens.py`](tests/test_cricketlens.py).

---

## Project layout

```
eag_assmt_plan_reason/
├── main.py                    # CLI entry point (auto-routes both tasks)
├── streamlit_app.py           # ★ web app with live step streaming
├── pyproject.toml             # uv / packaging
├── prompt_qualification.md    # ★ assignment: prompt qualified by Claude vs the 5 rules
├── prompt_audit.md            # ★ assignment: before prompt + 5-rule audit + after
├── sample_run.txt             # deterministic 3-scenario trace
├── live_run.txt               # ★ GPT-4o-mini + real cricketdata.org trace
├── .env.example               # OPENAI_API_KEY + CRICAPI_KEY template
├── README.md
├── cricketlens/
│   ├── __init__.py
│   ├── models.py              # Pydantic boundaries + structured output
│   ├── data.py                # bundled sample dataset (no network needed)
│   ├── cricapi.py             # live cricketdata.org client: players + IPL matches (cached)
│   ├── tools.py               # player tools + match tools (find_ipl_match, scorecard)
│   ├── prompts.py             # naive + qualified compare + match + verifier prompts
│   ├── agent.py               # task router, ReAct loop, parallel dispatch, verifier, bounds, on_step
│   └── llm.py                 # OpenAI GPT-4o-mini native-tool-calling brain (both tasks)
├── match_run.txt              # ★ live IPL turning-points trace
└── tests/
    └── test_cricketlens.py
```

---

## Notes & honesty

- **Cricket data** is real when `CRICAPI_KEY` is set — pulled live from
  cricketdata.org and cached to `.cricapi_cache.json` to respect the ~100/day
  free limit. Without the key it uses the small bundled sample dataset in
  `data.py`.
- The live API exposes **career aggregates per format (matches, runs, average,
  strike rate), not recent-innings scores**. So for live data the form index is
  computed from average + strike rate with neutral consistency; the sample data
  additionally has `last5_scores` for a recency/consistency signal. The
  `source` field on every `PlayerStats` records which path produced it.
- **Reasoning** is driven by **GPT-4o-mini** via native function-calling when
  `OPENAI_API_KEY` is set. The deterministic `OfflineBrain` is a key-free
  stand-in implementing the identical `propose()` contract so the project and
  tests run with zero network.
