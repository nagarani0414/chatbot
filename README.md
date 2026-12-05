# Member Services Chatbot — multi-turn, tool-using, guardrailed

A conversational assistant for a fictional health plan ("Meridian Health
Plan — Gold PPO"). Unlike single-turn Q&A, this is a **dialogue system**:
it remembers what you're talking about, asks for missing details before
acting, uses tools over plan data, refuses what it shouldn't answer, and
hands off to a human with context.

**Python 3 standard library only** — no dependencies, no network
required. An optional LLM layer exists but is **off by default** (no
API key → the bot is purely deterministic). All data is synthetic.
Demo member for the verification flow: member ID `M-1001`, date of
birth `1985-04-12`.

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
- **Escalation with a summary — and a callback option.** "Talk to a
  human" hands off with the recent topics attached, so the member
  doesn't repeat themselves; or the member can leave a phone number
  and preferred time and get a callback with the same summary.
- **Identity verification before claim data.** Claim details sit
  behind a member-ID + date-of-birth check. Unverified sessions see
  nothing — not even which claims exist; 3 failed attempts lock the
  session and route to a human.
- **Claim disambiguation.** "My claim" with several on file lists
  them by date and service type only (no amounts, no status) and asks
  which one; selection by number, date, or claim ID resolves it.
- **Coverage checks with prior-auth flags.** "Is an MRI covered?"
  answers covered / not covered plus whether prior authorization is
  required, from a procedure dataset — and abstains on procedures it
  doesn't know instead of guessing.
- **Full appointment lifecycle.** Book, then reschedule or cancel by
  follow-up ("reschedule my appointment") or by confirmation code,
  with summaries at each step. Plus prescription refills against the
  member's medication list, confirmed with a refill ID.
- **An LLM layer that can't go rogue (optional, off by default).**
  See the architecture section: the LLM may only classify when the
  rules abstain (and only into a known intent) and rephrase grounded
  answers (and only if every fact survives). Guardrails run before
  it is ever called.
- **Evaluation as a gate.** 22 scripted golden dialogues (57 turns)
  score intent accuracy, reply content, and behavior flags
  (abstained / escalated / verification_locked / rescheduled /
  callback_scheduled …) per turn. CI fails below 100%.

## Results (verified 2026-12-05)

```
dialogues: 22/22 complete
turns:     57/57 correct (100%)
tests:     58 passing (engine 9, tools + guardrails 8, API 5,
           LLM layer 13, scenarios 23)
```

## Architecture — deterministic core, optional LLM at the edges

```
member message
   │
   ▼
guardrails ──────────── crisis / emergency / medical-advice answered
   │                     here; the LLM never sees these messages
   ▼
pending flow? ───────── slot filling owns the turn (verification,
   │                     booking, claim pick, refill, callback…)
   ▼
rule classifier ─────── confident? ──► route to handler
   │ abstains
   ▼
LLM intent proposal ─── accepted ONLY if it names a known intent;
   │                     unknown/garbage/error → deterministic
   │                     "unknown" handler
   ▼
handlers + tools ────── benefits KB, claims, providers, coverage,
   │                     scheduling, pharmacy — data comes ONLY
   │                     from tools, never from the LLM
   ▼
benefits answer? ────── facts + citation computed first; the LLM may
                         rephrase, and the result is used ONLY if
                         every dollar figure and the citation survive
                         verbatim — else the deterministic text ships
```

Every reply carries `path`: `"rules"` or `"llm-assisted"`, so
telemetry can show exactly how often the LLM contributed and the
eval can prove the deterministic path is unchanged when it is off.
**With no environment variables set, behavior is byte-for-byte the
rules-only bot** — the 58 tests and 57/57 eval pass with the LLM
disabled, and the LLM tests run against a stub, never the network.

## Run it

```bash
python3 src/main.py            # interactive chat
python3 src/main.py --demo     # scripted conversation, no typing
python3 src/api.py             # HTTP API on :8080
python3 evals/run_eval.py      # golden dialogues (exits non-zero < 100%)
python3 tests/test_engine.py
python3 tests/test_tools.py
python3 tests/test_api.py
python3 tests/test_llm.py
python3 tests/test_scenarios.py
```

To enable the LLM layer (any OpenAI-compatible endpoint):

```bash
export CHATBOT_LLM_API_KEY=...            # required — no key, no LLM
export CHATBOT_LLM_BASE_URL=https://api.openai.com/v1   # default
export CHATBOT_LLM_MODEL=gpt-4o-mini                    # default
export CHATBOT_LLM_TIMEOUT=5                            # seconds
```

HTTP API: `GET /health`, `POST /chat {"session": "s1", "message": "..."}`,
`GET /sessions/<id>` (turn history). Malformed JSON or a missing message
returns 400; unknown paths 404.

## Layout

```
data/benefits.json    8 plan sections with member-wording aliases
data/claims.json      4 synthetic claims + member record (ID + DOB)
data/providers.json   6-provider directory (specialty, city, availability)
data/coverage.json    6 procedures: covered flag + prior-auth flag
data/pharmacy.json    3 medications on file (name, dose, pharmacy)
src/intents.py        deterministic intent + entity extraction (model-swappable)
src/engine.py         session state, routing, verification gate,
                      follow-ups, slot filling, escalation + callback
src/llm.py            optional LLM layer: null / HTTP / stub clients
src/tools.py          benefits KB, claims, providers, coverage,
                      appointments (book/reschedule/cancel), refills
src/guardrails.py     medical-advice deflection, emergency + crisis handling
src/main.py           CLI (interactive + --demo)
src/api.py            stdlib HTTP API
evals/                22 golden dialogues + runner (CI gate)
tests/                58 tests in 5 files
```

## Design trade-offs

- **Deterministic intents, on purpose.** The classifier is a transparent
  scored phrase matcher. The engine only consumes (intent, entities), so
  a learned model or an LLM router drops in behind `intents.classify`
  without touching dialogue policy — which is where the product behavior
  (and the testability) lives.
- **The LLM is a fallback, not the brain.** It is consulted at exactly
  two points — intent proposal when the rules abstain, and rephrasing
  of already-grounded benefits answers — and both acceptance checks
  are deterministic (known-intent whitelist; fact-preservation check).
  If it is off, slow, down, or wrong, the member gets the rules-based
  reply and never knows. Claim and provider data never pass through
  it at all.
- **Verification is a gate, not a prompt.** The claim handler cannot
  be reached with data until the session is verified; the
  disambiguation list deliberately withholds amounts and statuses.
  The lockout is per-session state, pinned by tests including the
  "correct credentials after lockout still don't unlock" case.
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

Swap the phrase matcher for a fine-tuned intent model (same
interface), put benefits retrieval on embeddings behind the same
abstention gate, connect the tools to the real claims, directory,
scheduling and pharmacy APIs, replace the demo ID+DOB check with real
member authentication (and never log the credentials), persist
sessions and appointments, and add confidence-tiered escalation:
low-confidence turns and all denial discussions route to humans with
the transcript summary attached. The LLM layer's shape wouldn't
change — proposal + rephrase behind deterministic acceptance checks —
only the endpoint and the eval set watching it would grow.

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
5. "Where does the LLM sit, and what stops it hallucinating?" — at two
   gated edges only. Its intent proposals are whitelist-checked; its
   rephrases are fact-checked against the grounded text before use;
   guardrails run before it; and it never touches claim or provider
   data. Off / error / timeout all degrade to the deterministic reply.
6. "How do you protect member data in chat?" — nothing claim-shaped
   leaves the bot until the session passes identity verification, the
   pick-a-claim list withholds amounts, and failed attempts lock the
   session rather than letting someone keep guessing.

---
*All data is synthetic and fictional. No real payer, member or employer data.*
