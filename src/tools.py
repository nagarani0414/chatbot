"""Tools over the synthetic plan data: benefits KB, claims, providers,
appointments. Each returns structured results; the engine formats them.
In production these are API calls (claims system, provider directory,
scheduling) behind the same function signatures.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

STOPWORDS = {
    "a", "an", "the", "is", "are", "do", "does", "i", "my", "me", "what",
    "how", "much", "for", "in", "on", "of", "to", "it", "and", "or",
    "can", "if", "about", "tell", "with", "per", "plan", "cover",
    "covered", "coverage",
}


def _load(name: str):
    return json.loads((DATA / name).read_text())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9$%]+", text.lower())
            if t not in STOPWORDS and len(t) > 1]


class BenefitsKB:
    """Grounded benefits answers: retrieve a section, quote it, cite it,
    or abstain. Same discipline as a RAG system, minus the LLM."""

    def __init__(self):
        doc = _load("benefits.json")
        self.plan = doc["plan"]
        self.sections = doc["sections"]
        self._index = {}
        self._titles = {}
        for s in self.sections:
            toks = set(_tokens(s["text"]))
            for a in s.get("aliases", []):
                toks |= set(_tokens(a))
            self._index[s["id"]] = toks
            self._titles[s["id"]] = set(_tokens(s["title"]))

    def lookup(self, question: str, hint_section: str | None = None):
        """Return (section, overlap_fraction) or (None, best_fraction).

        Ranking score = matched specific tokens + title matches (a title
        hit means the section is *about* the term, not just mentioning
        it — "deductible" appears in the PCP text, but the deductible
        section is the one titled for it). The abstention gate stays on
        the plain overlap fraction.
        """
        q = set(_tokens(question))
        # Conversation context wins for follow-ups: if the section under
        # discussion covers the question's terms, stay on it. Without
        # this, "and out of network?" after a PCP answer jumps to the
        # deductible section, whose title also contains "out".
        if hint_section:
            hinted = next((s for s in self.sections
                           if s["id"] == hint_section), None)
            if hinted is not None and q:
                frac = len(q & self._index[hint_section]) / len(q)
                if frac >= 0.4:
                    return hinted, frac
        best, best_frac, best_score = None, 0.0, -1.0
        for s in self.sections:
            matched = len(q & self._index[s["id"]])
            frac = matched / len(q) if q else 0.0
            score = matched + len(q & self._titles[s["id"]])
            if score > best_score:
                best, best_frac, best_score = s, frac, score
        if best is not None and best_frac >= 0.4:
            return best, best_frac
        return None, best_frac


class PlanTools:
    def __init__(self):
        self.kb = BenefitsKB()
        claims_doc = _load("claims.json")
        self.member = claims_doc["member"]
        self.claims = {c["id"]: c for c in claims_doc["claims"]}
        self.providers = _load("providers.json")["providers"]
        self.procedures = _load("coverage.json")["procedures"]
        self.medications = _load("pharmacy.json")["medications"]
        self.appointments: dict[str, dict] = {}
        self._appt_seq = 0
        self._refill_seq = 0

    # -- identity ---------------------------------------------------------
    def verify_member(self, member_id: str, dob: str) -> bool:
        """Exact match on member ID (case-insensitive) + DOB
        (YYYY-MM-DD) against the synthetic member record."""
        return ((member_id or "").strip().upper()
                == self.member["id"].upper()
                and (dob or "").strip() == self.member["dob"])

    # -- claims ---------------------------------------------------------
    def claim_status(self, claim_id: str):
        return self.claims.get(claim_id)

    def list_claims(self):
        return list(self.claims.values())

    # -- coverage ---------------------------------------------------------
    def coverage_for(self, text: str):
        """Match a procedure by name or alias; None = unknown, and the
        engine abstains rather than guessing coverage."""
        t = text.lower()
        for p in self.procedures:
            names = [p["name"].lower()] + [a.lower()
                                            for a in p.get("aliases", [])]
            if any(n in t for n in names):
                return p
        return None

    # -- pharmacy ---------------------------------------------------------
    def find_medication(self, text: str):
        t = text.lower()
        for m in self.medications:
            names = [m["name"].lower()] + [a.lower()
                                            for a in m.get("aliases", [])]
            if any(n in t for n in names):
                return m
        return None

    def request_refill(self, medication: dict) -> dict:
        self._refill_seq += 1
        return {"id": f"RXF-{5000 + self._refill_seq}",
                "medication": medication["name"],
                "dose": medication["dose"],
                "pharmacy": medication["pharmacy"],
                "ready": "tomorrow after 10am"}

    # -- providers ------------------------------------------------------
    def find_providers(self, specialty: str | None = None,
                       city: str | None = None):
        out = [p for p in self.providers
               if (specialty is None or p["specialty"] == specialty)
               and (city is None or p["city"] == city)]
        return out

    def provider_by_hint(self, hint: str):
        for p in self.providers:
            if hint.lower() in p["name"].lower():
                return p
        return None

    # -- appointments ---------------------------------------------------
    def book(self, provider: dict, when: str) -> dict:
        self._appt_seq += 1
        appt = {"confirmation": f"APT-{1000 + self._appt_seq}",
                "provider_id": provider["id"],
                "provider": provider["name"],
                "specialty": provider["specialty"],
                "city": provider["city"],
                "when": when}
        self.appointments[appt["confirmation"]] = appt
        return appt

    def get_appointment(self, confirmation: str):
        return self.appointments.get(confirmation)

    def reschedule(self, confirmation: str, when: str):
        appt = self.appointments.get(confirmation)
        if appt is not None:
            appt["when"] = when
        return appt

    def cancel_appointment(self, confirmation: str):
        return self.appointments.pop(confirmation, None)
