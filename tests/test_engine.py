import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from engine import Chatbot  # noqa: E402


class TestEngine(unittest.TestCase):
    def setUp(self):
        self.bot = Chatbot()

    def test_benefits_grounded_with_citation(self):
        out = self.bot.reply("t1", "How much is a primary care visit?")
        self.assertEqual(out["intent"], "benefits")
        self.assertIn("$25", out["reply"])
        self.assertEqual(out["citations"], ["PCP-01"])

    def test_followup_uses_context(self):
        self.bot.reply("t2", "What is my deductible?")
        out = self.bot.reply("t2", "And for my family?")
        self.assertEqual(out["intent"], "benefits")
        self.assertIn("$2,000", out["reply"])

    def test_sessions_are_isolated(self):
        self.bot.reply("a", "What is my deductible?")
        out = self.bot.reply("b", "And for my family?")
        self.assertNotEqual(out.get("citations"), ["DED-01"])

    def test_abstains_on_uncovered_topic(self):
        out = self.bot.reply("t3", "Does the plan cover acupuncture?")
        self.assertTrue(out.get("abstained"))

    def _verify(self, sid):
        # Claim access is gated: member ID + DOB before any claim data.
        self.bot.reply(sid, "Check my claim")
        self.bot.reply(sid, "M-1001")
        out = self.bot.reply(sid, "1985-04-12")
        self.assertIn("verified", out["reply"])

    def test_claim_followup(self):
        self._verify("t4")
        self.bot.reply("t4", "Status of claim C-1002?")
        out = self.bot.reply("t4", "When was it submitted?")
        self.assertEqual(out["intent"], "claim_status")
        self.assertIn("2026-11-25", out["reply"])

    def test_unknown_claim_id(self):
        self._verify("t5")
        out = self.bot.reply("t5", "Status of claim C-9999?")
        self.assertIn("don't see a claim C-9999", out["reply"])

    def test_provider_followup_city_switch(self):
        self.bot.reply("t6", "Find me a cardiologist in Springfield")
        out = self.bot.reply("t6", "Any in Riverside?")
        self.assertEqual(out["intent"], "find_provider")
        self.assertIn("Dr. M. Osei", out["reply"])

    def test_booking_slot_filling(self):
        out = self.bot.reply("t7", "Book an appointment with Dr. Chen")
        self.assertIn("What day", out["reply"])
        out = self.bot.reply("t7", "December 12")
        self.assertIn("APT-", out["reply"])

    def test_escalation_flag(self):
        out = self.bot.reply("t8", "I want to talk to a human")
        self.assertTrue(out.get("escalated"))


if __name__ == "__main__":
    unittest.main()
