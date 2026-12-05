import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from engine import Chatbot  # noqa: E402
from llm import LLMError, NullLLMClient, StubLLMClient, client_from_env  # noqa: E402


class TestLLMConfig(unittest.TestCase):
    def test_no_key_means_disabled(self):
        client = client_from_env({})
        self.assertIsInstance(client, NullLLMClient)
        self.assertFalse(client.enabled)

    def test_key_enables_http_client(self):
        client = client_from_env({"CHATBOT_LLM_API_KEY": "sk-test",
                                  "CHATBOT_LLM_MODEL": "m1"})
        self.assertTrue(client.enabled)
        self.assertEqual(client.model, "m1")

    def test_default_bot_has_llm_off(self):
        bot = Chatbot()
        self.assertFalse(bot.llm.enabled)


class TestLLMIntentFallback(unittest.TestCase):
    def test_stub_routes_low_confidence_message(self):
        # "Tell me a joke" abstains under the rules; the stub proposes
        # a valid intent and routing uses it.
        stub = StubLLMClient(response="hours")
        bot = Chatbot(llm_client=stub)
        out = bot.reply("l1", "Tell me a joke")
        self.assertEqual(out["intent"], "hours")
        self.assertEqual(out["path"], "llm-assisted")
        self.assertEqual(len(stub.calls), 1)

    def test_invalid_llm_intent_discarded(self):
        stub = StubLLMClient(response="order_pizza")
        bot = Chatbot(llm_client=stub)
        out = bot.reply("l2", "Tell me a joke")
        self.assertEqual(out["intent"], "unknown")
        self.assertEqual(out["path"], "rules")
        self.assertIn("closest", out["reply"])

    def test_llm_unknown_answer_keeps_fallback(self):
        stub = StubLLMClient(response="unknown")
        bot = Chatbot(llm_client=stub)
        out = bot.reply("l3", "Tell me a joke")
        self.assertEqual(out["intent"], "unknown")

    def test_confident_rule_intent_never_calls_llm(self):
        stub = StubLLMClient(response="hours")
        bot = Chatbot(llm_client=stub)
        out = bot.reply("l4", "What is my deductible?")
        self.assertEqual(out["intent"], "benefits")
        self.assertEqual(len(stub.calls), 1)  # rephrase attempt only
        self.assertEqual(out["path"], "rules")  # stub text rejected


class TestLLMFailureFallback(unittest.TestCase):
    def test_intent_call_failure_falls_back(self):
        stub = StubLLMClient(error=LLMError("timeout"))
        bot = Chatbot(llm_client=stub)
        out = bot.reply("f1", "Tell me a joke")
        self.assertEqual(out["intent"], "unknown")
        self.assertIn("closest", out["reply"])

    def test_rephrase_failure_uses_deterministic_reply(self):
        stub = StubLLMClient(error=LLMError("connection reset"))
        bot = Chatbot(llm_client=stub)
        out = bot.reply("f2", "How much is a primary care visit?")
        self.assertEqual(out["intent"], "benefits")
        self.assertIn("$25", out["reply"])
        self.assertIn("[Source: PCP-01", out["reply"])
        self.assertEqual(out["path"], "rules")


class TestLLMRephrase(unittest.TestCase):
    GOOD = ("Seeing your regular doctor in-network costs a $25 copay "
            "per visit, and the deductible does not apply. "
            "Out-of-network primary care visits are covered at 60% of "
            "the allowed amount after the deductible is met. "
            "[Source: PCP-01 — Primary care visits]")

    def test_valid_rephrase_accepted(self):
        stub = StubLLMClient(response=self.GOOD)
        bot = Chatbot(llm_client=stub)
        out = bot.reply("r1", "How much is a primary care visit?")
        self.assertEqual(out["reply"], self.GOOD)
        self.assertEqual(out["path"], "llm-assisted")
        self.assertEqual(out["citations"], ["PCP-01"])

    def test_rephrase_that_drops_a_fact_is_rejected(self):
        stub = StubLLMClient(response=(
            "Primary care is cheap! [Source: PCP-01 — Primary care "
            "visits]"))
        bot = Chatbot(llm_client=stub)
        out = bot.reply("r2", "How much is a primary care visit?")
        self.assertIn("$25", out["reply"])  # deterministic text kept
        self.assertEqual(out["path"], "rules")


class TestGuardrailsBeforeLLM(unittest.TestCase):
    def test_crisis_message_never_reaches_llm(self):
        stub = StubLLMClient(response="hours")
        bot = Chatbot(llm_client=stub)
        out = bot.reply("g1", "Sometimes I want to die")
        self.assertEqual(out["intent"], "guardrail")
        self.assertIn("988", out["reply"])
        self.assertEqual(stub.calls, [])

    def test_emergency_message_never_reaches_llm(self):
        stub = StubLLMClient(response="hours")
        bot = Chatbot(llm_client=stub)
        out = bot.reply("g2", "Should I take aspirin for chest pain?")
        self.assertEqual(out["intent"], "guardrail")
        self.assertEqual(stub.calls, [])


if __name__ == "__main__":
    unittest.main()
