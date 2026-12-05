"""Dialogue engine: session state, intent routing, context carry-over,
slot-filling, escalation.

Design: the engine is a deterministic state machine over (intent,
entities, session). Everything a learned model or an LLM would replace
lives behind `intents.classify` and the answer formatting — the
dialogue policy (what to ask next, when to escalate, what to remember)
is the product, and it is fully testable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import guardrails
import intents
from llm import LLMError, client_from_env
from tools import PlanTools

FOLLOW_UP_MARKERS = ["what about", "how about", "and for", "family",
                     "spouse", "my wife", "my husband", "my kids",
                     "my children", "out of network", "out-of-network"]

ABSTAIN = ("I don't have that in the plan information I can access, and "
           "I don't want to guess about your coverage. I can connect you "
           "with a member-services representative, or you can check the "
           "plan booklet. Would you like me to escalate?")


@dataclass
class Session:
    id: str
    last_intent: str | None = None
    last_section: str | None = None       # benefits topic under discussion
    last_claim: str | None = None         # claim under discussion
    last_specialty: str | None = None     # provider search context
    last_city: str | None = None
    pending: dict = field(default_factory=dict)  # slot-filling state
    turns: list = field(default_factory=list)    # (user, intent) history
    answer_path: str = "rules"  # "rules" | "llm-assisted" (last reply)
    verified: bool = False          # identity check passed (claims gate)
    verify_attempts: int = 0        # failed verification attempts
    verify_locked: bool = False     # locked after 3 failed attempts
    last_appointment: str | None = None  # confirmation code, for
    #                                      reschedule / cancel follow-ups
    callback: dict | None = None    # {"phone": ..., "time": ...}


class Chatbot:
    def __init__(self, tools: PlanTools | None = None, llm_client=None):
        self.tools = tools or PlanTools()
        # No key in the environment -> NullLLMClient -> LLM path off,
        # behavior identical to the rules-only bot.
        self.llm = llm_client if llm_client is not None \
            else client_from_env()
        self.sessions: dict[str, Session] = {}

    def session(self, session_id: str) -> Session:
        if session_id not in self.sessions:
            self.sessions[session_id] = Session(id=session_id)
        return self.sessions[session_id]

    # ------------------------------------------------------------------
    def reply(self, session_id: str, text: str) -> dict:
        s = self.session(session_id)
        s.answer_path = "rules"
        guard = guardrails.check(text)
        if guard is not None:
            s.turns.append((text, "guardrail"))
            return self._out(s, "guardrail", guard)
        if s.pending:  # an open slot-filling flow owns the next turn
            out = self._continue_pending(s, text)
            if out is not None:
                return out
        intent, _score, ent = intents.classify(text)
        if intent == "unknown" and s.last_section and any(
                m in text.lower() for m in FOLLOW_UP_MARKERS):
            intent = "benefits"  # "and for my family?" stays on topic
        if intent == "unknown" and s.last_specialty and ent.get("city"):
            intent = "find_provider"  # "any in Riverside?" reuses specialty
        if intent == "unknown":
            proposed = self._llm_intent(text)
            if proposed is not None:
                intent = proposed
                s.answer_path = "llm-assisted"
        s.turns.append((text, intent))
        handler = getattr(self, f"_do_{intent}", self._do_unknown)
        return handler(s, text, ent)

    def _out(self, s: Session, intent: str, message: str,
             **extra) -> dict:
        s.last_intent = intent
        return {"session": s.id, "intent": intent, "reply": message,
                "path": s.answer_path, **extra}

    # -- optional LLM layer (off unless configured; see llm.py) ----------
    def _llm_intent(self, text: str) -> str | None:
        """Ask the LLM to classify ONLY when the rules abstained. The
        answer is accepted only if it is exactly one of the known
        intents; anything else is discarded and routing falls back to
        the deterministic unknown handler. Guardrails already ran."""
        if not getattr(self.llm, "enabled", False):
            return None
        known = ", ".join(sorted(intents.INTENTS))
        try:
            raw = self.llm.complete(
                "You classify a health-plan member's message into one "
                f"intent from this list: {known}. Reply with exactly "
                "one intent name and nothing else. If none fits, reply "
                "'unknown'.",
                text)
        except LLMError:
            return None
        proposed = (raw or "").strip().lower().splitlines()[0].strip() \
            if raw and raw.strip() else ""
        if proposed in intents.INTENTS and proposed != "unknown":
            return proposed
        return None

    def _maybe_rephrase(self, s: Session, section: dict,
                        deterministic: str) -> str:
        """Let the LLM rephrase a grounded benefits answer. Facts and
        the citation are computed first; the candidate is accepted
        only if every dollar figure from the source section survives
        verbatim and the citation marker is intact — otherwise the
        deterministic text is used unchanged."""
        if not getattr(self.llm, "enabled", False):
            return deterministic
        import re as _re
        marker = f"[Source: {section['id']} — {section['title']}]"
        try:
            raw = self.llm.complete(
                "Rephrase the plan text for a member, in at most two "
                "short sentences. Use ONLY the facts given: keep every "
                "dollar amount and percentage exactly as written, add "
                "no facts, and end with the citation line verbatim.",
                f"Plan text: {section['text']}\nCitation: {marker}")
        except LLMError:
            return deterministic
        cand = (raw or "").strip()
        amounts = _re.findall(r"\$\d[\d,]*", section["text"])
        if (not cand or marker not in cand
                or any(a not in cand for a in amounts)
                or len(cand) > 3 * len(deterministic)):
            return deterministic
        s.answer_path = "llm-assisted"
        return cand

    # -- simple intents ---------------------------------------------------
    def _do_greeting(self, s, text, ent):
        return self._out(s, "greeting",
                         "Hello! I can help with benefits and copays, "
                         "whether a procedure is covered, claim status "
                         "(after a quick ID check), finding an in-network "
                         "provider, booking, rescheduling or cancelling "
                         "an appointment, or a prescription refill. What "
                         "would you like to do?")

    def _do_goodbye(self, s, text, ent):
        return self._out(s, "goodbye",
                         "Thanks for chatting. Take care!")

    def _do_thanks(self, s, text, ent):
        return self._out(s, "thanks",
                         "You're welcome. Anything else I can help with?")

    def _do_hours(self, s, text, ent):
        return self._out(s, "hours",
                         "Member services is open Mon-Fri, 8am-8pm ET, at "
                         "1-800-555-0142. I'm available 24/7 for plan "
                         "questions.")

    def _do_escalate(self, s, text, ent):
        topics = [t for _u, t in s.turns[-3:]]
        s.pending = {"flow": "callback", "step": "phone"}
        return self._out(
            s, "escalate",
            "Of course — connecting you to a member-services "
            "representative. I've attached a summary of what we discussed "
            f"({', '.join(topics) or 'general questions'}) so you won't "
            "have to repeat yourself. Typical wait is under 5 minutes. "
            "If you'd rather we call you back, just give me a phone "
            "number and I'll set up a callback instead.",
            escalated=True)

    def _do_callback(self, s, text, ent):
        s.pending = {"flow": "callback", "step": "phone"}
        return self._out(s, "callback",
                         "Of course — what's the best 10-digit phone "
                         "number to call you back on?")

    def _do_unknown(self, s, text, ent):
        return self._out(s, "unknown",
                         "I want to make sure I help with the right thing. "
                         "I can answer benefits questions, check whether "
                         "a procedure is covered, check a claim, find a "
                         "provider, book, reschedule or cancel an "
                         "appointment, or request a refill — which "
                         "sounds closest?")

    # -- benefits ---------------------------------------------------------
    def _do_benefits(self, s, text, ent):
        section, _frac = self.tools.kb.lookup(text, hint_section=s.last_section)
        if section is None:
            return self._out(s, "benefits", ABSTAIN, abstained=True)
        s.last_section = section["id"]
        deterministic = (f"{section['text']} "
                         f"[Source: {section['id']} — {section['title']}]")
        return self._out(s, "benefits",
                         self._maybe_rephrase(s, section, deterministic),
                         citations=[section["id"]])

    # -- claims (behind identity verification) ---------------------------
    def _do_claim_status(self, s, text, ent):
        claim_id = ent.get("claim_id") or s.last_claim
        if not s.verified:
            return self._start_verification(s, claim_id)
        return self._claim_details(s, claim_id)

    def _start_verification(self, s, claim_id=None):
        """Claim data is never shown to an unverified session. The
        target claim (if any) is remembered, never revealed, until the
        member passes the member-ID + DOB check."""
        if claim_id:
            s.last_claim = claim_id
        if s.verify_locked:
            return self._out(
                s, "verify_identity",
                "Claim access for this session is locked after too many "
                "failed verification attempts. A representative can "
                "verify you another way — just say 'talk to a human' "
                "and I'll connect you.",
                verification_locked=True)
        s.pending = {"flow": "verify", "step": "member_id"}
        return self._out(
            s, "verify_identity",
            "Before I share claim details, I need to verify it's you. "
            "What's your member ID? (It's on your plan card.)")

    def _continue_verify(self, s, text, ent):
        if s.pending.get("step") == "member_id":
            member_id = ent.get("member_id") or text.strip().upper()
            s.pending = {"flow": "verify", "step": "dob",
                         "member_id": member_id}
            return self._out(s, "verify_identity",
                             "Thanks. And your date of birth? "
                             "(YYYY-MM-DD)")
        m = re.search(r"\b(19|20)\d{2}-\d{2}-\d{2}\b", text)
        dob = m.group(0) if m else text.strip()
        member_id = s.pending.get("member_id", "")
        if self.tools.verify_member(member_id, dob):
            s.verified = True
            s.pending = {}
            if s.last_claim:
                out = self._claim_details(s, s.last_claim)
                out["reply"] = "You're verified — thanks. " + out["reply"]
                return out
            return self._out(s, "verify_identity",
                             "You're verified — thanks. How can I help?")
        s.verify_attempts += 1
        if s.verify_attempts >= 3:
            s.verify_locked = True
            s.pending = {}
            return self._out(
                s, "verify_identity",
                "That doesn't match either — that's 3 failed attempts, "
                "so I've locked claim access for this session to "
                "protect your information. A representative can verify "
                "you another way: just say 'talk to a human'.",
                verification_locked=True)
        s.pending = {"flow": "verify", "step": "member_id"}
        return self._out(
            s, "verify_identity",
            f"That doesn't match our records (attempt "
            f"{s.verify_attempts} of 3). Let's try again — what's "
            "your member ID?",
            verification_failed=True)

    def _claim_details(self, s, claim_id):
        """Only ever called for a verified session."""
        if claim_id is None:
            claims = self.tools.list_claims()
            if len(claims) > 1:
                # Disambiguate WITHOUT amounts or status: dates and
                # service types only, until the member picks one.
                s.pending = {"flow": "pick_claim"}
                lines = [f"{i}. {c['submitted']} — {c['service']} "
                         f"({c['id']})"
                         for i, c in enumerate(claims, 1)]
                return self._out(
                    s, "claim_status",
                    "You have a few claims on file — which one do you "
                    "mean?\n" + "\n".join(lines)
                    + "\nReply with the number or the claim ID.",
                    disambiguation=True)
            claim_id = claims[0]["id"]
        claim = self.tools.claim_status(claim_id)
        if claim is None:
            return self._out(s, "claim_status",
                             f"I don't see a claim {claim_id} on your "
                             "account. The claims I can see are: "
                             + ", ".join(c["id"] for c in self.tools.list_claims())
                             + ".")
        s.last_claim = claim_id
        msg = (f"Claim {claim['id']} ({claim['service']}, "
               f"{claim['provider']}) was submitted {claim['submitted']} "
               f"and is {claim['status'].upper()}. "
               f"Billed ${claim['amount_billed']:.2f}; "
               f"plan paid ${claim['amount_paid']:.2f}; "
               f"you owe ${claim['member_owes']:.2f}. {claim['note']}")
        return self._out(s, "claim_status", msg, claim=claim_id)

    def _continue_pick_claim(self, s, text, ent):
        claims = self.tools.list_claims()
        claim_id = ent.get("claim_id")
        if claim_id is None and text.strip().isdigit():
            idx = int(text.strip()) - 1
            if 0 <= idx < len(claims):
                claim_id = claims[idx]["id"]
        if claim_id is None:
            for c in claims:  # selection by submitted date
                if c["submitted"] in text:
                    claim_id = c["id"]
                    break
        if claim_id is None:
            return self._out(s, "claim_status",
                             "I didn't catch which one — reply with "
                             "the number (1-"
                             f"{len(claims)}), the date, or the claim "
                             "ID.")
        s.pending = {}
        return self._claim_details(s, claim_id)

    # -- coverage check -----------------------------------------------------
    def _do_coverage_check(self, s, text, ent):
        proc = self.tools.coverage_for(text)
        if proc is None:
            return self._out(
                s, "coverage_check",
                "I don't have that in the coverage information I can "
                "check, and I don't want to guess about your coverage. "
                "A member-services representative can confirm it — "
                "would you like me to escalate?",
                abstained=True)
        if proc["covered"]:
            auth = ("It requires prior authorization, so your provider "
                    "needs approval before the service."
                    if proc["prior_auth"] else
                    "No prior authorization is needed.")
            msg = f"Yes — {proc['name']} is covered under your plan. {auth}"
            if proc.get("note"):
                msg += f" Note: {proc['note']}"
        else:
            msg = (f"No — {proc['name']} is not covered under your plan. "
                   f"{proc.get('note', '')}").strip()
        return self._out(s, "coverage_check", msg,
                         covered=proc["covered"],
                         prior_auth=proc["prior_auth"],
                         procedure=proc["name"])

    # -- pharmacy / refill --------------------------------------------------
    def _do_refill(self, s, text, ent):
        med = self.tools.find_medication(text)
        if med is None:
            names = ", ".join(m["name"] for m in self.tools.medications)
            s.pending = {"flow": "refill"}
            return self._out(s, "refill",
                             "I can set up that refill. Which medication "
                             f"do you need? I see these on your file: "
                             f"{names}.")
        return self._finish_refill(s, med)

    def _finish_refill(self, s, med):
        rec = self.tools.request_refill(med)
        s.pending = {}
        return self._out(
            s, "refill",
            f"Refill requested: {rec['medication']} ({rec['dose']}) at "
            f"{rec['pharmacy']}. Refill ID {rec['id']} — it'll be ready "
            f"for pickup {rec['ready']}.",
            refill_id=rec["id"])

    def _continue_refill(self, s, text, ent):
        med = self.tools.find_medication(text)
        if med is None:
            names = ", ".join(m["name"] for m in self.tools.medications)
            return self._out(s, "refill",
                             "I don't see that medication on your file. "
                             f"The ones I can refill are: {names}.")
        return self._finish_refill(s, med)

    # -- providers --------------------------------------------------------
    def _do_find_provider(self, s, text, ent):
        specialty = ent.get("specialty") or s.last_specialty
        city = ent.get("city") or s.last_city
        if specialty:
            s.last_specialty = specialty
        if city:
            s.last_city = city
        results = self.tools.find_providers(specialty, city)
        if not results:
            return self._out(s, "find_provider",
                             "I couldn't find an in-network "
                             f"{specialty or 'provider'}"
                             f"{' in ' + city if city else ''}. Want me to "
                             "widen the search to nearby cities?")
        lines = []
        for p in results:
            avail = (f"next available {p['next_available']}"
                     if p["accepting"] else "not accepting new patients")
            lines.append(f"- {p['name']} ({p['specialty']}, {p['city']}, "
                         f"{p['network']}) — {avail}")
        scope = f"{specialty or 'providers'}"
        scope += f" in {city}" if city else ""
        return self._out(s, "find_provider",
                         f"Here are in-network {scope}:\n" + "\n".join(lines))

    # -- appointments (slot filling) ---------------------------------------
    def _do_book_appointment(self, s, text, ent):
        provider = None
        if ent.get("doctor_hint"):
            provider = self.tools.provider_by_hint(ent["doctor_hint"])
        if provider is None and s.last_specialty:
            cands = [p for p in self.tools.find_providers(
                s.last_specialty, s.last_city) if p["accepting"]]
            provider = cands[0] if cands else None
        when = ent.get("date") or ent.get("date_text")
        if provider is None:
            s.pending = {"flow": "book", "missing": "provider"}
            return self._out(s, "book_appointment",
                             "Happy to book that. Which provider would you "
                             "like to see? You can name a doctor, or I can "
                             "search by specialty and city.")
        if when is None:
            s.pending = {"flow": "book", "provider_id": provider["id"],
                         "missing": "date"}
            return self._out(s, "book_appointment",
                             f"Booking with {provider['name']} "
                             f"({provider['specialty']}, {provider['city']}). "
                             f"Their next available day is "
                             f"{provider['next_available']}. What day works "
                             "for you?")
        appt = self.tools.book(provider, when)
        return self._finish_booking(s, appt)

    def _finish_booking(self, s, appt):
        s.pending = {}
        s.last_appointment = appt["confirmation"]
        return self._out(s, "book_appointment",
                         f"Booked: {appt['provider']} ({appt['specialty']}, "
                         f"{appt['city']}) on {appt['when']}. Confirmation "
                         f"{appt['confirmation']}. You'll get a reminder the "
                         "day before.", appointment=appt)

    # -- reschedule / cancel ------------------------------------------------
    def _resolve_appointment(self, s, ent):
        conf = ent.get("appointment_id") or s.last_appointment
        return (self.tools.get_appointment(conf) if conf else None), conf

    def _do_reschedule_appointment(self, s, text, ent):
        appt, conf = self._resolve_appointment(s, ent)
        if appt is None:
            return self._out(
                s, "reschedule_appointment",
                "I don't have a booked appointment in this session to "
                "reschedule. If you booked earlier, give me the "
                "confirmation code (like APT-1001), or say 'book an "
                "appointment' to make a new one.")
        when = ent.get("date") or ent.get("date_text")
        if when is None:
            s.pending = {"flow": "reschedule", "confirmation": conf}
            return self._out(
                s, "reschedule_appointment",
                f"Your appointment with {appt['provider']} is on "
                f"{appt['when']}. What new day works for you?")
        return self._finish_reschedule(s, conf, when)

    def _finish_reschedule(self, s, conf, when):
        appt = self.tools.reschedule(conf, when)
        s.pending = {}
        return self._out(
            s, "reschedule_appointment",
            f"Rescheduled: {appt['provider']} ({appt['specialty']}, "
            f"{appt['city']}) is now on {appt['when']}. Confirmation "
            f"{appt['confirmation']} (unchanged).",
            appointment=appt, rescheduled=True)

    def _do_cancel_appointment(self, s, text, ent):
        appt, conf = self._resolve_appointment(s, ent)
        if appt is None:
            return self._out(
                s, "cancel_appointment",
                "I don't have a booked appointment in this session to "
                "cancel. If you have a confirmation code (like "
                "APT-1001), I can cancel with that.")
        gone = self.tools.cancel_appointment(conf)
        if s.last_appointment == conf:
            s.last_appointment = None
        return self._out(
            s, "cancel_appointment",
            f"Cancelled: {gone['provider']} ({gone['specialty']}, "
            f"{gone['city']}) on {gone['when']}. Confirmation "
            f"{gone['confirmation']} is now cancelled.",
            cancelled=True)

    # -- callback (offered at escalation) ------------------------------------
    def _continue_callback(self, s, text, ent):
        if s.pending.get("step") == "phone":
            m = re.search(r"(\d{3}[- ]?\d{3}[- ]?\d{4})", text)
            if not m:
                return self._out(
                    s, "escalate",
                    "I can set that up — what's the best 10-digit phone "
                    "number to call you back on?")
            s.callback = {"phone": m.group(1)}
            s.pending = {"flow": "callback", "step": "time"}
            return self._out(
                s, "escalate",
                f"Got it — {m.group(1)}. When's a good time to call: "
                "morning, afternoon, or a specific time?")
        s.callback = {**(s.callback or {}), "time": text.strip()}
        s.pending = {}
        topics = [t for _u, t in s.turns[-3:]]
        return self._out(
            s, "escalate",
            f"Callback set: we'll call {s.callback['phone']} "
            f"({s.callback['time']}). The representative will have your "
            f"summary — topics discussed: "
            f"{', '.join(topics) or 'general questions'} — so you "
            "won't have to repeat yourself.",
            escalated=True, callback_scheduled=True,
            callback=s.callback)

    # -- pending-flow dispatcher ---------------------------------------------
    def _continue_pending(self, s: Session, text: str):
        flow = s.pending.get("flow")
        if flow == "verify":
            _i, _sc, ent = intents.classify(text)
            return self._continue_verify(s, text, ent)
        if flow == "pick_claim":
            _i, _sc, ent = intents.classify(text)
            return self._continue_pick_claim(s, text, ent)
        if flow == "refill":
            _i, _sc, ent = intents.classify(text)
            return self._continue_refill(s, text, ent)
        if flow == "callback":
            _i, _sc, ent = intents.classify(text)
            return self._continue_callback(s, text, ent)
        if flow == "reschedule":
            _i, _sc, ent = intents.classify(text)
            when = ent.get("date") or ent.get("date_text") \
                or text.strip()
            return self._finish_reschedule(
                s, s.pending["confirmation"], when)
        if flow != "book":
            return None
        _intent, _score, ent = intents.classify(text)
        if s.pending.get("missing") == "provider":
            provider = None
            if ent.get("doctor_hint"):
                provider = self.tools.provider_by_hint(ent["doctor_hint"])
            if provider is None:
                specialty = ent.get("specialty") or s.last_specialty
                city = ent.get("city") or s.last_city
                cands = [p for p in self.tools.find_providers(specialty, city)
                         if p["accepting"]]
                provider = cands[0] if cands else None
            if provider is None:
                return self._out(s, "book_appointment",
                                 "I still need a provider — a doctor's name, "
                                 "or a specialty and city to search.")
            when = ent.get("date") or ent.get("date_text")
            if when is None:
                s.pending = {"flow": "book", "provider_id": provider["id"],
                             "missing": "date"}
                return self._out(s, "book_appointment",
                                 f"{provider['name']} it is. Their next "
                                 f"available day is "
                                 f"{provider['next_available']}. What day "
                                 "works for you?")
            return self._finish_booking(s, self.tools.book(provider, when))
        if s.pending.get("missing") == "date":
            when = ent.get("date") or ent.get("date_text") or text.strip()
            provider = next(p for p in self.tools.providers
                            if p["id"] == s.pending["provider_id"])
            return self._finish_booking(s, self.tools.book(provider, when))
        return None
