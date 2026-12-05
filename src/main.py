"""CLI for the member-services chatbot.

    python3 src/main.py            interactive chat
    python3 src/main.py --demo     scripted conversation (no typing)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import Chatbot  # noqa: E402

DEMO = [
    "Hi there",
    "What is my deductible?",
    "And for my family?",
    "Check my claim",
    "M-1001",
    "1985-04-12",
    "Check my claim",
    "2",
    "When was it submitted?",
    "Is an MRI covered?",
    "I need a refill of my lisinopril",
    "Find me a cardiologist in Springfield",
    "Any in Riverside?",
    "Book an appointment with Dr. Chen",
    "December 12",
    "Reschedule my appointment",
    "December 19",
    "Cancel my appointment",
    "Does the plan cover acupuncture?",
    "Should I take ibuprofen for chest pain?",
    "This is frustrating, I want to talk to a human",
    "555-123-4567",
    "Tomorrow morning",
]


def main() -> None:
    bot = Chatbot()
    if "--demo" in sys.argv:
        for msg in DEMO:
            out = bot.reply("demo", msg)
            print(f"You: {msg}\nBot [{out['intent']}]: {out['reply']}\n")
        return
    print("Meridian member-services chatbot (synthetic data). "
          "Type 'quit' to exit.")
    while True:
        try:
            msg = input("You: ").strip()
        except EOFError:
            break
        if msg.lower() in {"quit", "exit"}:
            break
        out = bot.reply("cli", msg)
        print(f"Bot [{out['intent']}]: {out['reply']}")


if __name__ == "__main__":
    main()
