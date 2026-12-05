import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from engine import Chatbot  # noqa: E402
from tools import PlanTools  # noqa: E402


def verify(bot, sid):
    bot.reply(sid, "Check my claim")
    bot.reply(sid, "M-1001")
    bot.reply(sid, "1985-04-12")


class TestVerificationGate(unittest.TestCase):
    def setUp(self):
        self.bot = Chatbot()

    def test_unverified_claim_request_leaks_nothing(self):
        out = self.bot.reply("v1", "What's the status of claim C-1002?")
        self.assertEqual(out["intent"], "verify_identity")
        self.assertIn("member ID", out["reply"])
        for secret in ("IN REVIEW", "$1,450", "Springfield Imaging",
                       "Medical records"):
            self.assertNotIn(secret, out["reply"])

    def test_successful_verification_then_details(self):
        self.bot.reply("v2", "What's the status of claim C-1002?")
        self.bot.reply("v2", "M-1001")
        out = self.bot.reply("v2", "1985-04-12")
        self.assertIn("verified", out["reply"])
        self.assertIn("IN REVIEW", out["reply"])  # remembered target

    def test_verification_persists_for_session(self):
        verify(self.bot, "v3")
        out = self.bot.reply("v3", "Status of claim C-1001?")
        self.assertEqual(out["intent"], "claim_status")
        self.assertIn("PAID", out["reply"])

    def test_wrong_credentials_count_and_retry(self):
        self.bot.reply("v4", "Check my claim")
        self.bot.reply("v4", "M-9999")
        out = self.bot.reply("v4", "1990-01-01")
        self.assertTrue(out.get("verification_failed"))
        self.assertIn("attempt 1 of 3", out["reply"])
        # and a correct retry still succeeds
        self.bot.reply("v4", "M-1001")
        out = self.bot.reply("v4", "1985-04-12")
        self.assertIn("verified", out["reply"])

    def test_three_failures_lock_the_session(self):
        self.bot.reply("v5", "Check my claim")
        out = None
        for _ in range(3):
            self.bot.reply("v5", "M-9999")
            out = self.bot.reply("v5", "1990-01-01")
        self.assertTrue(out.get("verification_locked"))
        # Even correct credentials no longer unlock claim data.
        out = self.bot.reply("v5", "Status of claim C-1001?")
        self.assertTrue(out.get("verification_locked"))
        self.assertNotIn("PAID", out["reply"])

    def test_tools_verify_member(self):
        tools = PlanTools()
        self.assertTrue(tools.verify_member("M-1001", "1985-04-12"))
        self.assertTrue(tools.verify_member("m-1001", "1985-04-12"))
        self.assertFalse(tools.verify_member("M-1001", "1985-04-13"))
        self.assertFalse(tools.verify_member("M-9999", "1985-04-12"))


class TestDisambiguation(unittest.TestCase):
    def setUp(self):
        self.bot = Chatbot()
        verify(self.bot, "d1")

    def test_lists_claims_without_amounts(self):
        out = self.bot.reply("d1", "Check my claim")
        self.assertTrue(out.get("disambiguation"))
        self.assertIn("2026-11-25", out["reply"])
        self.assertIn("MRI", out["reply"])
        self.assertNotIn("$", out["reply"])

    def test_select_by_number(self):
        self.bot.reply("d1", "Check my claim")
        out = self.bot.reply("d1", "2")
        self.assertIn("C-1002", out["reply"])
        self.assertIn("IN REVIEW", out["reply"])

    def test_select_by_claim_id(self):
        self.bot.reply("d1", "Check my claim")
        out = self.bot.reply("d1", "C-1003")
        self.assertIn("DENIED", out["reply"])

    def test_select_by_date(self):
        self.bot.reply("d1", "Check my claim")
        out = self.bot.reply("d1", "the one from 2026-12-03")
        self.assertIn("C-1004", out["reply"])


class TestRescheduleCancel(unittest.TestCase):
    def setUp(self):
        self.bot = Chatbot()
        self.bot.reply("r1", "Book an appointment with Dr. Chen")
        out = self.bot.reply("r1", "December 12")
        self.conf = out["appointment"]["confirmation"]

    def test_reschedule_two_step(self):
        out = self.bot.reply("r1", "Reschedule my appointment")
        self.assertEqual(out["intent"], "reschedule_appointment")
        self.assertIn("What new day", out["reply"])
        out = self.bot.reply("r1", "December 19")
        self.assertTrue(out.get("rescheduled"))
        self.assertIn("December 19", out["reply"])
        self.assertIn(self.conf, out["reply"])  # same confirmation

    def test_reschedule_by_confirmation_code(self):
        out = self.bot.reply("r1", f"Reschedule {self.conf} to "
                                   "2026-12-20")
        # date may come via the pending step; either way it lands
        if not out.get("rescheduled"):
            out = self.bot.reply("r1", "2026-12-20")
        self.assertTrue(out.get("rescheduled"))
        appt = self.bot.tools.get_appointment(self.conf)
        self.assertEqual(appt["when"], "2026-12-20")

    def test_cancel(self):
        out = self.bot.reply("r1", "Cancel my appointment")
        self.assertTrue(out.get("cancelled"))
        self.assertIsNone(self.bot.tools.get_appointment(self.conf))
        out = self.bot.reply("r1", "Cancel my appointment")
        self.assertIn("don't have a booked appointment", out["reply"])

    def test_cancel_with_nothing_booked(self):
        bot = Chatbot()
        out = bot.reply("r9", "Cancel my appointment")
        self.assertIn("don't have a booked appointment", out["reply"])


class TestCoverageCheck(unittest.TestCase):
    def setUp(self):
        self.bot = Chatbot()

    def test_covered_with_prior_auth(self):
        out = self.bot.reply("c1", "Is an MRI covered?")
        self.assertEqual(out["intent"], "coverage_check")
        self.assertTrue(out["covered"])
        self.assertIn("prior authorization", out["reply"])

    def test_covered_without_prior_auth(self):
        out = self.bot.reply("c2", "Is physical therapy covered?")
        self.assertTrue(out["covered"])
        self.assertIn("No prior authorization", out["reply"])

    def test_not_covered(self):
        out = self.bot.reply("c3", "Is cosmetic surgery covered?")
        self.assertFalse(out["covered"])
        self.assertIn("not covered", out["reply"])

    def test_unknown_procedure_abstains(self):
        out = self.bot.reply("c4", "Does the plan cover acupuncture?")
        self.assertTrue(out.get("abstained"))


class TestRefill(unittest.TestCase):
    def setUp(self):
        self.bot = Chatbot()

    def test_refill_named_medication(self):
        out = self.bot.reply("p1", "I need a refill of my lisinopril")
        self.assertEqual(out["intent"], "refill")
        self.assertIn("RXF-", out["reply"])
        self.assertIn("City Pharmacy", out["reply"])
        self.assertTrue(out.get("refill_id"))

    def test_refill_asks_which_medication(self):
        out = self.bot.reply("p2", "I need a refill")
        self.assertIn("Which medication", out["reply"])
        out = self.bot.reply("p2", "Metformin")
        self.assertIn("RXF-", out["reply"])
        self.assertIn("Metformin", out["reply"])

    def test_refill_unknown_medication(self):
        self.bot.reply("p3", "I need a refill")
        out = self.bot.reply("p3", "Ozempic")
        self.assertIn("don't see that medication", out["reply"])


class TestCallback(unittest.TestCase):
    def setUp(self):
        self.bot = Chatbot()

    def test_callback_captured_into_escalation(self):
        out = self.bot.reply("k1", "I want to talk to a human")
        self.assertTrue(out.get("escalated"))
        self.assertIn("call you back", out["reply"])
        out = self.bot.reply("k1", "555-123-4567")
        self.assertIn("good time", out["reply"])
        out = self.bot.reply("k1", "Tomorrow morning")
        self.assertTrue(out.get("callback_scheduled"))
        self.assertIn("555-123-4567", out["reply"])
        self.assertIn("Tomorrow morning", out["reply"])
        self.assertEqual(out["callback"]["phone"], "555-123-4567")

    def test_callback_reprompts_for_valid_phone(self):
        self.bot.reply("k2", "Please call me back")
        out = self.bot.reply("k2", "my mobile")
        self.assertIn("10-digit", out["reply"])
        out = self.bot.reply("k2", "555 123 4567")
        self.assertIn("good time", out["reply"])


if __name__ == "__main__":
    unittest.main()
