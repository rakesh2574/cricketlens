# CricketLens — Prompt Audit (Assignment Step 2 & 3)

This is the deliverable Rohan asked for: take an existing prompt for a multi-step
agent task, audit it against the five **Future-Now Prompting Rules** (Section 10),
and produce a new **qualified prompt**.

---

## The original ("before") prompt

```text
You are CricketLens, a cricket assistant. The user will ask you to compare
players and recommend who to pick. Use the tools to get stats and figure out
the best player. Give a helpful answer.
```

It works *sometimes*. It also has no output contract, no tool-call format, no
reasoning structure, no self-check, and no fallback path — so its failures are
silent and unparseable.

---

## Audit against the five Future-Now rules

| Rule | Requirement | Before | Verdict |
|------|-------------|--------|---------|
| **1. JSON for function calls** | Tool calls must be structured JSON, parseable & validatable | "Use the tools" — no format given; model free-styles | ❌ Fail |
| **2. Internal self-check** | Model validates its own answer before committing | None | ❌ Fail |
| **3. Call out reasoning type** | Tag each step (arithmetic / logical / entity-lookup …) | None | ❌ Fail |
| **4. Fallbacks for errors/uncertainty** | Explicit path when a tool fails or verification disagrees | None — silent failure | ❌ Fail |
| **5. Explicit reasoning prompt** | Step-by-step reasoning + rigid function-call & final-answer format | "Give a helpful answer" — maximally vague | ❌ Fail |

Five out of five violated. This is exactly the "works sometimes" prompt the
section warns about.

---

## What changed, and why

1. **Added a rigid OUTPUT CONTRACT** (Rule 5). The model must respond with
   *exactly one line*: either a `FUNCTION_CALL: {...}` or a `FINAL_ANSWER: {...}`.
   This makes the output machine-parseable and lets a downstream Pydantic model
   validate it. *Why:* Section 8 — format predictability is what downstream code
   depends on; vague instructions give vague (unparseable) answers.

2. **Specified the JSON tool-call dialect** (Rule 1):
   `{"name": ..., "args": {...}, "reasoning_type": ...}`. *Why:* easy to parse,
   extend, and validate; Pydantic gives the schema for free.

3. **Required a `reasoning_type` on every call** (Rule 3):
   `entity_lookup | arithmetic | logical | planning | fallback | verification`.
   *Why:* meta-reasoning reduces errors, and typed steps double as free analytics
   ("most failures happen during entity_lookup").

4. **Wrote out the PLAN with explicit dependencies** (Section 9):
   stats → form score → compare → answer, noting which steps are independent
   (parallelizable) and which depend on prior output. *Why:* pure-LLM planning
   drifts past ~5 steps; spelling out the dependency chain keeps state coherent.

5. **Added a SELF-CHECK step** (Rule 2): confirm the pick is the highest-form
   player and that reasons are grounded in fetched numbers before answering.

6. **Added an explicit FALLBACK path** (Rule 4): on a tool error, call
   `fallback_reasoning` instead of inventing stats; never retry a failing call
   more than once. *Why:* don't fail silently, and bound the fallback so the
   loop can't hang.

7. **Added a SEPARATE verifier prompt** (Section 7). This is distinct from the
   in-prompt self-check: the verifier sees only the question, the fetched form
   scores, and the proposed answer — never the chain of thought — so it catches
   subtle errors the self-check rationalizes away. It returns a structured
   `Verdict`.

---

## The qualified ("after") prompt

The full qualified prompt lives in code at
[`cricketlens/prompts.py`](cricketlens/prompts.py) as `QUALIFIED_PROMPT`
(version `cricketlens-qualified-v1`), with the independent `VERIFIER_PROMPT`
alongside it. Logging the version on every run makes the prompt part of the
audited API contract (Section 8: "treat prompts like code").

### Five-rule checklist on the qualified prompt

| Rule | Where it shows up | Verdict |
|------|-------------------|---------|
| 1. JSON tool calls | `FUNCTION_CALL: {"name":...,"args":{...}}` contract | ✅ |
| 2. Self-check | "Before emitting FINAL_ANSWER, silently confirm…" | ✅ |
| 3. Reasoning-type tags | mandatory `"reasoning_type"` on every call | ✅ |
| 4. Fallbacks | `fallback_reasoning` path + "don't retry more than once" | ✅ |
| 5. Explicit reasoning + rigid format | PLAN section + "EXACTLY ONE line" contract | ✅ |

The bounds the rules ask for (wall-clock, turn-count, fallback-depth — Rule 10)
are enforced in the **agent loop**, not the prompt, since a prompt cannot
guarantee termination. See `cricketlens/agent.py`.
