# Prompt Qualification (Assignment Step 1)

> The assignment asks you to **qualify your prompt using ChatGPT / Cursor / Claude**
> against the five Future-Now rules. This file is that qualification, performed by
> **Claude (Opus 4.x)** on the `QUALIFIED_PROMPT` (version `cricketlens-qualified-v1`)
> from [`cricketlens/prompts.py`](cricketlens/prompts.py).

## Prompt submitted for qualification

The full `QUALIFIED_PROMPT` and `VERIFIER_PROMPT` strings (see `prompts.py`).

## Claude's verdict — rule by rule

| Rule | Requirement | Verdict | Note from the qualifier |
|------|-------------|---------|--------------------------|
| 1. JSON for function calls | Tool calls are structured JSON | ✅ Pass | `FUNCTION_CALL: {"name","args","reasoning_type"}` is explicit and a concrete example is given. Good. |
| 2. Internal self-check | Model validates before committing | ✅ Pass | The "Before emitting FINAL_ANSWER, silently confirm…" block is present and specific (checks pick == highest form, reasons grounded in data). |
| 3. Call out reasoning type | Each step tagged with reasoning kind | ✅ Pass | `reasoning_type` is mandatory and the allowed enum is listed. |
| 4. Fallbacks for errors/uncertainty | Explicit recovery path | ✅ Pass | `fallback_reasoning` path is named, with "do not invent stats" and "do not retry a failing call more than once". |
| 5. Explicit reasoning + rigid format | Step-by-step + rigid output contract | ✅ Pass | PLAN section + "Respond with EXACTLY ONE line" satisfies both halves. |

**Overall: QUALIFIED.** All five rules are satisfied.

## Improvement suggestions the qualifier raised (and how they were addressed)

A real audit doesn't just rubber-stamp. Claude flagged three refinements:

1. *"Rule 5 — what happens when only one player can be resolved?"* The prompt
   says compare ≥2 players but doesn't tell the model how to degrade gracefully.
   → **Addressed in the loop**, not the prompt: the agent returns a low-confidence
   single-player recommendation with an explicit "comparison incomplete" reason
   (see the tool-failure scenario in `sample_run.txt`).

2. *"Rule 4 — bound the fallback."* The prompt says "don't retry more than once"
   but a prompt cannot guarantee termination. → **Addressed in the loop** via
   `max_fallback_depth` (plus `max_turns` and `timeout_s`) — the three independent
   bounds from Rule 10.

3. *"Rule 2 vs a real verifier."* The in-prompt self-check and the external
   verifier should be clearly separated so the model doesn't conflate them.
   → **Addressed**: `VERIFIER_PROMPT` is a separate prompt for a separate pass that
   never sees the chain of thought.

## Structured evaluator output (the assignment's rubric)

Running the **Prompt Evaluation Assistant** rubric (9 criteria) against the two
qualified prompts in `prompts.py`. This is the structured "test output" the
assignment asks the README to point to.

### `QUALIFIED_PROMPT` (player-comparison task)

```json
{
  "explicit_reasoning": true,
  "structured_output": true,
  "tool_separation": true,
  "conversation_loop": true,
  "instructional_framing": true,
  "internal_self_checks": true,
  "reasoning_type_awareness": true,
  "fallbacks": true,
  "overall_clarity": "Excellent. 'REASON STEP BY STEP' + a numbered PLAN drive explicit reasoning; the FUNCTION_CALL/FINAL_ANSWER JSON contract makes output parseable; reasoning_type tags separate lookup/arithmetic/logical steps; the loop feeds tool results back each turn; a SELF-CHECK precedes the answer and a separate verifier runs after; fallback_reasoning + 'don't retry' handle errors. All nine criteria met."
}
```

### `MATCH_PROMPT` (IPL turning-points task)

```json
{
  "explicit_reasoning": true,
  "structured_output": true,
  "tool_separation": true,
  "conversation_loop": true,
  "instructional_framing": true,
  "internal_self_checks": true,
  "reasoning_type_awareness": true,
  "fallbacks": true,
  "overall_clarity": "Excellent. Same skeleton: explicit step-by-step plan (find_ipl_match -> get_match_scorecard -> analyse), rigid FINAL_ANSWER schema (MatchAnalysis), reasoning_type tags, a grounding self-check, a separate match verifier, and a fallback path for missing matches/scorecards. All nine criteria met."
}
```

Note on criterion 1: the prompts originally expressed reasoning *procedurally*
(a numbered PLAN). A literal "REASON STEP BY STEP — think before you act" line
was added to both so the explicit-reasoning criterion is unambiguously satisfied.

## How to reproduce this qualification yourself

Paste the `QUALIFIED_PROMPT` into ChatGPT/Claude with:

```
You are a strict prompt auditor. Check whether the prompt below follows these five rules,
one by one, and give a pass/fail + reason for each:
  1. Uses JSON for function calls
  2. Includes an internal self-check
  3. Tags each step with its reasoning type
  4. Has a fallback path for errors/uncertainty
  5. Gives an explicit step-by-step reasoning instruction AND a rigid output format
Then state whether the prompt is QUALIFIED overall.

<PROMPT>
... paste QUALIFIED_PROMPT here ...
</PROMPT>
```
