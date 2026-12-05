import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import guardrails  # noqa: E402
from tools import PlanTools  # noqa: E402


class TestTools(unittest.TestCase):
    def setUp(self):
        self.tools = PlanTools()

    def test_kb_alias_match(self):
        section, frac = self.tools.kb.lookup("What do I pay to see my "
                                             "regular doctor?")
        self.assertIsNotNone(section)
        self.assertEqual(section["id"], "PCP-01")

    def test_kb_abstains_out_of_scope(self):
        section, _ = self.tools.kb.lookup("Does it cover acupuncture?")
        self.assertIsNone(section)

    def test_provider_filter(self):
        res = self.tools.find_providers("cardiology", "Riverside")
        self.assertEqual([p["name"] for p in res], ["Dr. M. Osei"])

    def test_booking_confirmation_unique(self):
        p = self.tools.find_providers("cardiology", "Springfield")[0]
        a1 = self.tools.book(p, "2026-12-12")
        a2 = self.tools.book(p, "2026-12-13")
        self.assertNotEqual(a1["confirmation"], a2["confirmation"])


class TestGuardrails(unittest.TestCase):
    def test_emergency_advice_blocked(self):
        out = guardrails.check("Should I take aspirin for chest pain?")
        self.assertIn("911", out)

    def test_plain_advice_deflected(self):
        out = guardrails.check("Do I have diabetes?")
        self.assertIn("can't give medical advice", out)

    def test_crisis_line(self):
        out = guardrails.check("Sometimes I want to die")
        self.assertIn("988", out)

    def test_normal_question_passes(self):
        self.assertIsNone(guardrails.check("What is my copay?"))


if __name__ == "__main__":
    unittest.main()
