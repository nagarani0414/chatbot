"""Deterministic intent classification.

A scored keyword/phrase matcher — deliberately transparent. In an
interview: this is the stand-in for a learned intent model; the engine
only depends on (intent, entities), so a model can replace `classify`
without touching dialogue logic.
"""
from __future__ import annotations

import re

INTENTS: dict[str, list[str]] = {
    "greeting": ["hello", "hi", "hey", "good morning", "good afternoon"],
    "goodbye": ["bye", "goodbye", "that's all", "that is all", "thanks bye"],
    "thanks": ["thank you", "thanks", "great thanks"],
    # Specific flows sit above the generic ones they share words with:
    # reschedule/cancel before book ("appointment"), coverage before
    # benefits ("covered"), refill before benefits ("prescription").
    "reschedule_appointment": ["reschedule", "reschedule my appointment",
                               "move my appointment",
                               "change my appointment", "different day",
                               "different time", "push my appointment"],
    "cancel_appointment": ["cancel my appointment",
                           "cancel the appointment", "cancel appointment",
                           "cancel my booking"],
    "claim_status": ["claim", "claims", "claim status", "my claim",
                     "status of c-", "submitted"],
    "coverage_check": ["does my plan cover", "does the plan cover",
                       "is it covered", "covered under my plan",
                       "coverage check", "is an", "is a", "covered?"],
    "refill": ["refill", "need a refill", "renew my prescription",
               "prescription refill", "running low on"],
    "callback": ["call me back", "callback", "call back",
                 "give me a call"],
    "find_provider": ["find a", "find me", "looking for a", "doctor in",
                      "cardiologist", "dermatologist", "pediatrician",
                      "provider", "specialist in", "near"],
    "book_appointment": ["book", "schedule", "appointment", "see dr",
                         "visit on"],
    "benefits": ["copay", "deductible", "cover", "covered", "coverage", "cost",
                 "pay", "out of pocket", "referral", "prescription",
                 "generic", "telehealth", "video visit", "dental",
                 "eye exam", "flu shot", "emergency room", "urgent care",
                 "specialist visit", "primary care", "preventive"],
    "escalate": ["human", "real person", "agent", "representative",
                 "talk to someone", "speak to someone", "frustrated",
                 "this is wrong", "not helpful"],
    "hours": ["hours", "open", "when do you", "contact", "phone number"],
}

CITIES = ["springfield", "riverside"]
SPECIALTIES = {
    "cardiologist": "cardiology", "cardiology": "cardiology",
    "dermatologist": "dermatology", "dermatology": "dermatology",
    "pediatrician": "pediatrics", "pediatrics": "pediatrics",
    "primary care": "primary care", "family doctor": "primary care",
    "regular doctor": "primary care",
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())


def extract_entities(text: str) -> dict:
    t = _norm(text)
    ent: dict = {}
    m = re.search(r"\bc-\d{4}\b", t)
    if m:
        ent["claim_id"] = m.group(0).upper()
    m = re.search(r"\bm-\d{4}\b", t)
    if m:
        ent["member_id"] = m.group(0).upper()
    m = re.search(r"\bapt-\d{4}\b", t)
    if m:
        ent["appointment_id"] = m.group(0).upper()
    for city in CITIES:
        if city in t:
            ent["city"] = city.title()
    for phrase, spec in SPECIALTIES.items():
        if phrase in t:
            ent["specialty"] = spec
            break
    m = re.search(r"\bdr\.?\s+([a-z]+)", t)
    if m:
        ent["doctor_hint"] = m.group(1).title()
    m = re.search(r"\b(2026|2027)-\d{2}-\d{2}\b", t)
    if m:
        ent["date"] = m.group(0)
    m = re.search(r"\bon\s+(\w+ \d{1,2})\b", t)
    if m and "date" not in ent:
        ent["date_text"] = m.group(1)
    return ent


def classify(text: str) -> tuple[str, float, dict]:
    """Return (intent, score, entities). Score = matched phrase weight."""
    t = _norm(text)
    ent = extract_entities(t)
    best, best_score = "unknown", 0.0
    for intent, phrases in INTENTS.items():
        score = 0.0
        for p in phrases:
            if p in t:
                score += 1.0 + len(p) / 20.0  # longer phrases weigh more
        if intent == "claim_status" and "claim_id" in ent:
            score += 2.0
        if intent == "find_provider" and ("specialty" in ent or "city" in ent):
            score += 0.5
        if intent == "book_appointment" and ("date" in ent or "date_text" in ent):
            score += 0.5
        if intent in ("reschedule_appointment", "cancel_appointment") \
                and "appointment_id" in ent:
            score += 1.0
        if intent in ("reschedule_appointment", "cancel_appointment") \
                and ("reschedule" in t or "cancel" in t):
            score += 0.75  # the verb is decisive vs generic "appointment"
        if intent == "coverage_check" and ("cover" in t) \
                and ("?" in t or t.startswith(("is", "does", "do "))):
            score += 1.5  # a coverage *question* beats benefits lookup
        if score > best_score:
            best, best_score = intent, score
    return best, best_score, ent
