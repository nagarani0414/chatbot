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
    "claim_status": ["claim", "claims", "claim status", "my claim",
                     "status of c-", "submitted"],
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
        if score > best_score:
            best, best_score = intent, score
    return best, best_score, ent
