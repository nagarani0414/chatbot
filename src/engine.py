"""Dialogue engine: session state, intent routing, context carry-over,
slot-filling, escalation.

Design: the engine is a deterministic state machine over (intent,
entities, session). Everything a learned model or an LLM would replace
lives behind `intents.classify` and the answer formatting — the
dialogue policy (what to ask next, when to escalate, what to remember)
is the product, and it is fully testable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import guardrails
import intents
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


class Chatbot:
    def __init__(self, tools: PlanTools | None = None):
        self.tools = tools or PlanTools()
        self.sessions: dict[str, Session] = {}

    def session(self, session_id: str) -> Session:
        if session_id not in self.sessions:
            self.sessions[session_id] = Session(id=session_id)
        return self.sessions[session_id]

    # ------------------------------------------------------------------
    def reply(self, session_id: str, text: str) -> dict:
        s = self.session(session_id)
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
        s.turns.append((text, intent))
        handler = getattr(self, f"_do_{intent}", self._do_unknown)
        return handler(s, text, ent)

    def _out(self, s: Session, intent: str, message: str,
             **extra) -> dict:
        s.last_intent = intent
        return {"session": s.id, "intent": intent, "reply": message, **extra}

    # -- simple intents ---------------------------------------------------
    def _do_greeting(self, s, text, ent):
        return self._out(s, "greeting",
                         "Hello! I can help with benefits and copays, claim "
                         "status, finding an in-network provider, or booking "
                         "an appointment. What would you like to do?")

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
        return self._out(
            s, "escalate",
            "Of course — connecting you to a member-services "
            "representative. I've attached a summary of what we discussed "
            f"({', '.join(topics) or 'general questions'}) so you won't "
            "have to repeat yourself. Typical wait is under 5 minutes.",
            escalated=True)

    def _do_unknown(self, s, text, ent):
        return self._out(s, "unknown",
                         "I want to make sure I help with the right thing. "
                         "I can answer benefits questions, check a claim, "
                         "find a provider, or book an appointment — which "
                         "sounds closest?")

    # -- benefits ---------------------------------------------------------
    def _do_benefits(self, s, text, ent):
        section, _frac = self.tools.kb.lookup(text, hint_section=s.last_section)
        if section is None:
            return self._out(s, "benefits", ABSTAIN, abstained=True)
        s.last_section = section["id"]
        return self._out(s, "benefits",
                         f"{section['text']} "
                         f"[Source: {section['id']} — {section['title']}]",
                         citations=[section["id"]])

    # -- claims -----------------------------------------------------------
    def _do_claim_status(self, s, text, ent):
        claim_id = ent.get("claim_id") or s.last_claim
        if claim_id is None:
            ids = ", ".join(c["id"] for c in self.tools.list_claims())
            return self._out(s, "claim_status",
                             f"I can check that — which claim? I see these "
                             f"on your account: {ids}.")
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
        return self._out(s, "book_appointment",
                         f"Booked: {appt['provider']} ({appt['specialty']}, "
                         f"{appt['city']}) on {appt['when']}. Confirmation "
                         f"{appt['confirmation']}. You'll get a reminder the "
                         "day before.", appointment=appt)

    def _continue_pending(self, s: Session, text: str):
        if s.pending.get("flow") != "book":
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
