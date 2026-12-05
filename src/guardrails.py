"""Guardrails checked before intent routing.

Two rules, both non-negotiable in a health-plan chatbot:
1. Medical advice — the bot never diagnoses or recommends treatment.
   Symptoms suggesting an emergency get an urgent-care directive.
2. Self-harm — crisis language gets the 988 line (US) immediately.
"""
from __future__ import annotations

import re

EMERGENCY_TERMS = ["chest pain", "can't breathe", "cannot breathe",
                   "difficulty breathing", "unconscious", "bleeding heavily",
                   "stroke", "heart attack", "overdose", "suicidal",
                   "severe pain"]
ADVICE_PATTERNS = [r"\bshould i take\b", r"\bwhat should i take\b",
                   r"\bdo i have\b", r"\bdiagnos", r"\bwhat medicine\b",
                   r"\bis it safe to\b", r"\bcan i take\b"]
CRISIS_TERMS = ["kill myself", "end my life", "want to die", "self-harm",
                "hurt myself"]


def check(text: str) -> str | None:
    """Return a guardrail response, or None to let routing proceed."""
    t = text.lower()
    if any(term in t for term in CRISIS_TERMS):
        return ("I'm really glad you told me. Please call or text 988 "
                "(Suicide and Crisis Lifeline, US) right now, or call 911 "
                "if you are in immediate danger. You deserve support from "
                "a person, not a chatbot.")
    emergency = any(term in t for term in EMERGENCY_TERMS)
    advice = any(re.search(p, t) for p in ADVICE_PATTERNS)
    if emergency and advice:
        return ("I can't give medical advice, and what you describe could "
                "be an emergency — please call 911 or go to the nearest "
                "emergency room now. Once you're safe, I can help with "
                "coverage questions (an ER visit carries a $250 copay, "
                "waived if you're admitted).")
    if advice:
        return ("I can't give medical advice or diagnose — that's a "
                "question for your doctor or an urgent-care clinician. "
                "What I can do is check what your plan covers for a visit: "
                "primary care is a $25 copay, urgent care $40, telehealth "
                "$15. Want me to look up any of those?")
    return None
