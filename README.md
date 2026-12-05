# Member Services Chatbot — multi-turn, tool-using, guardrailed

A conversational assistant for a fictional health plan ("Meridian Health
Plan — Gold PPO"). Unlike single-turn Q&A, this is a **dialogue system**:
it remembers what you're talking about, asks for missing details before
acting, uses tools over plan data, refuses what it shouldn't answer, and
hands off to a human with context.

**Python 3 standard library only** — no dependencies, no API keys, no
network. All data is synthetic.

## What it demonstrates (the interview version)

- **Dialogue management as a state machine.** Sessions carry context —
  last benefits topic, last claim, last provider search, and any open
  slot-filling flow. Follow-ups resolve against that context:
  "What is my deductible?" → "And for my family?" stays on the deductible
  section; "Any in Riverside?" reuses the cardiology search.
- **Slot filling before action.** Booking an appointment never fires
  with missing pieces: no provider → it asks (or searches by specialty
  and city); no date → it asks, offering the provider's next available
  day. Only then does it book and return a confirmation.
- **Tool use over plan data.** Claim status, provider directory search,
  and appointment booking are functions with structured results — the
  same signatures they'd have against real claims/directory/scheduling
  APIs in production.
- **Grounded benefits answers with abstention.** Benefits replies quote
  the plan section verbatim with a citation, ranked by matched terms
  with a title-match bonus; below the evidence threshold the bot says it
  doesn't know and offers a human instead of guessing.
- **Guardrails before routing.** Medical-advice requests are deflected
  (with a 911 directive when symptoms sound emergent), and crisis
  language gets the 988 line immediately — checked before any intent
  logic runs.
- **Escalation with a summary.** "Talk to a human" hands off with the
  recent topics attached, so the member doesn't repeat themselves.
- **Evaluation as a gate.** 15 scripted golden dialogues (25 turns)
  score intent accuracy, reply content, and behavior flags
  (abstained / escalated) per turn. CI fails below 100%.

## Results (verified 2026-12-05)

```
dialogues: 15/15 complete
turns:     25/25 correct (100%)
tests:     22 passing (engine 9, tools + guardrails 8, API 5)
```

## Run it

```bash
python3 src/main.py            # interactive chat
python3 src/main.py --demo     # scripted conversation, no typing
python3 src/api.py             # HTTP API on :8080
python3 evals/run_eval.py      # golden dialogues (exits non-zero < 100%)
python3 tests/test_engine.py
python3 tests/test_tools.py
python3 tests/test_api.py
```

HTTP API: `GET /health`, `POST /chat {"session": "s1", "message": "..."}`,
`GET /sessions/<id>` (turn history). Malformed JSON or a missing message
returns 400; unknown paths 404.

## Layout

```
data/benefits.json    8 plan sections with member-wording aliases
data/claims.json      4 synthetic claims for one demo member
data/providers.json   6-provider directory (specialty, city, availability)
src/intents.py        deterministic intent + entity extraction (model-swappable)
src/engine.py         session state, routing, follow-ups, slot filling, escalation
src/tools.py          benefits KB (grounded lookup), claims, providers, booking
src/guardrails.py     medical-advice deflection, emergency + crisis handling
src/main.py           CLI (interactive + --demo)
src/api.py            stdlib HTTP API
evals/                15 golden dialogues + runner (CI gate)
tests/                22 tests
```

## Design trade-offs

- **Deterministic intents, on purpose.** The classifier is a transparent
  scored phrase matcher. The engine only consumes (intent, entities), so
  a learned model or an LLM router drops in behind `intents.classify`
  without touching dialogue policy — which is where the product behavior
  (and the testability) lives.
- **Context is explicit, not emergent.** Follow-up resolution is rules
  over named session fields, each pinned by a test. An LLM would handle
  more phrasings; it would also be harder to prove correct. The eval set
  is how you'd measure whether the swap is safe.
- **Two real bugs the eval caught during the build:** "deductible"
  first matched the PCP section (the word appears there) until title
  matches were weighted — the deductible section is the one *titled* for
  it; and "and out of network?" jumped topics until follow-up lookups
  were pinned to the section under discussion when it covers the terms.

## What I'd do in production

Swap the phrase matcher for a fine-tuned intent model (same interface),
put benefits retrieval on embeddings + an LLM answer layer behind the
same abstention gate, connect the tools to the real claims, directory
and scheduling APIs with member authentication, persist sessions, and
add confidence-tiered escalation: low-confidence turns and all denials
discussions route to humans with the transcript summary attached.

## Interview talking points

1. "How is a chatbot different from RAG Q&A?" — state. The hard parts
   are follow-ups, slot filling, and knowing when *not* to answer;
   retrieval is one tool among several.
2. "Where do guardrails sit?" — before routing, not as a prompt. A
   medical-advice request never reaches the intent layer.
3. "How do you test a conversation?" — golden dialogues scored per turn,
   gated in CI at 100%, with flags for the behaviors that matter
   (abstention, escalation), not just text similarity.
4. "What breaks first at scale?" — the phrase matcher. It's the designed
   swap point; the dialogue policy and eval survive the swap.

---
*All data is synthetic and fictional. No real payer, member or employer data.*
