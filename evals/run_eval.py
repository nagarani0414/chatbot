"""Golden-dialogue evaluation: scripted multi-turn conversations scored
per turn on intent accuracy and reply content, per dialogue on
completion. Exits non-zero if any metric drops below 100% (CI gate).

Run:  python3 evals/run_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from engine import Chatbot  # noqa: E402


def main() -> int:
    base = Path(__file__).resolve().parent.parent
    dialogues = json.loads((base / "evals" / "golden_dialogues.json")
                           .read_text())["dialogues"]
    bot = Chatbot()
    turns_ok = turns_total = 0
    dialogues_ok = 0
    failures = []
    for d in dialogues:
        sid = f"eval-{d['id']}"
        d_ok = True
        for turn in d["turns"]:
            out = bot.reply(sid, turn["user"])
            turns_total += 1
            problems = []
            if out["intent"] != turn["intent"]:
                problems.append(f"intent {out['intent']} != {turn['intent']}")
            for needle in turn.get("contains", []):
                if needle.lower() not in out["reply"].lower():
                    problems.append(f"reply missing {needle!r}")
            flag = turn.get("flag")
            if flag and not out.get(flag):
                problems.append(f"flag {flag} not set")
            if problems:
                d_ok = False
                failures.append((d["id"], turn["user"], problems))
            else:
                turns_ok += 1
        dialogues_ok += d_ok
    print(f"dialogues: {dialogues_ok}/{len(dialogues)} complete")
    print(f"turns:     {turns_ok}/{turns_total} correct "
          f"({turns_ok / max(turns_total, 1):.0%})")
    for did, user, problems in failures:
        print(f"  FAIL [{did}] {user!r}: {'; '.join(problems)}")
    return 0 if turns_ok == turns_total else 1


if __name__ == "__main__":
    sys.exit(main())
