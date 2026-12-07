"""Model-free tests for the real response parser, hybrid routing, and renderer."""

import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from action_engine import ActionEngine, Catalog, ExecutionContext, OrderRepository
from action_engine.rendering import render_confirmation_result, render_tool_result
from intentRecognizer import IntentRecognizer
from intentRecognizer.action_planning import (
    ACTION_CLARIFICATION,
    ACTION_PENDING,
    ACTION_RETRY,
    MAX_OUTPUT_BYTES,
    MAX_OUTPUT_TOKENS,
    PlanningContext,
)
from intentRecognizer.llm import LLMRecognizer

LINE = {"item_id": "pepperoni", "size": "large", "quantity": 2}
CLAIM = "I added the items and your order is confirmed."


def proposal(tool, arguments=None):
    return {"tool": tool, "arguments": {} if arguments is None else arguments}


class FakeOllama:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if callable(self.reply):
            return self.reply()
        content = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return {"message": {"content": content}}


class ActionProposalTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.catalog = Catalog()
        self.orders = OrderRepository(Path(temporary) / "orders.sqlite3")
        self.engine = ActionEngine(self.catalog, self.orders)
        self.context = ExecutionContext("connection-owner-example")

    def execute(self, tool, arguments=None):
        return self.engine.execute(proposal(tool, arguments), self.context)

    def planning_context(self):
        return PlanningContext(self.catalog.variants, self.execute("get_cart").data)

    def recognize(self, reply, *, classifier=False, test_mode=False, **kwargs):
        self.client = FakeOllama(reply)
        recognizer = LLMRecognizer(client=self.client, test_mode=test_mode)
        return recognizer.recognize(
            kwargs.pop("query", "remove one pepperoni"), {"order": {}, "general": {}},
            recognized_intent="order", original_conf=0.9, classifier=classifier,
            planning_context=self.planning_context(), **kwargs,
        )

    def assert_rejected(self, reply, code):
        before = self.execute("get_cart").data
        result = self.recognize(reply)
        self.assertEqual(result.action_error, code)
        self.assertIsNone(result.action_proposal)
        self.assertTrue(result.error)
        self.assertEqual(len(self.client.calls), 1)
        self.assertNotIn(CLAIM, result.response)
        self.assertEqual(self.execute("get_cart").data, before)

    def test_parses_every_tool_without_dispatching_it(self):
        for candidate in (
            proposal("get_menu"),
            proposal("add_to_cart", LINE),
            proposal("remove_from_cart", LINE),
            proposal("get_cart"),
            proposal("get_cart", {"review_for_checkout": False}),
            proposal("get_cart", {"review_for_checkout": True}),
            proposal("clear_cart"),
        ):
            with self.subTest(candidate=candidate):
                before = self.execute("get_cart").data
                result = self.recognize({"response": CLAIM, "action_proposal": candidate})
                self.assertEqual(result.action_proposal, candidate)
                self.assertEqual(result.response, ACTION_PENDING)
                self.assertEqual(result.generated_response, CLAIM)
                self.assertEqual(self.execute("get_cart").data, before)
                self.assertEqual(len(self.client.calls), 1)
                self.assertEqual(self.client.calls[0]["format"], "json")
                self.assertEqual(self.client.calls[0]["options"]["num_predict"], MAX_OUTPUT_TOKENS)

    def test_missing_and_null_proposals_use_safe_clarification(self):
        for fields in ({}, {"action_proposal": None}):
            with self.subTest(fields=fields):
                result = self.recognize({"response": CLAIM, **fields})
                self.assertIsNone(result.action_proposal)
                self.assertIsNone(result.action_error)
                self.assertEqual(result.response, ACTION_CLARIFICATION)

    def test_fallback_classifier_parses_proposal_and_classification_fields(self):
        result = self.recognize(
            {"intent": "general", "confidence": 0.81, "response": "", "action_proposal": proposal("get_cart")},
            classifier=True,
        )
        self.assertEqual((result.intent, result.confidence, result.mode), ("general", 0.81, "classifier"))
        self.assertEqual(result.action_proposal, proposal("get_cart"))

    def test_response_generator_uses_earlier_classification(self):
        result = self.recognize({"response": "", "action_proposal": proposal("get_cart")})
        self.assertEqual((result.intent, result.confidence, result.mode), ("order", 0.9, "response_generator"))
        self.assertEqual(result.action_proposal, proposal("get_cart"))

    def test_classification_only_keeps_original_schema_and_ignores_planning_context(self):
        result = self.recognize({"intent": "order", "confidence": 0.83}, test_mode=True)
        self.assertEqual((result.intent, result.confidence, result.response), ("order", 0.83, ""))
        self.assertIsNone(result.action_proposal)
        self.assertIsNone(result.action_error)
        system_prompt = self.client.calls[0]["messages"][0]["content"]
        self.assertNotIn("action_proposal", system_prompt)
        self.assertNotIn("get_cart", system_prompt)
        self.assertNotIn("options", self.client.calls[0])

    def test_legacy_conversational_response_is_preserved_without_opt_in(self):
        client = FakeOllama({"response": "Thanks for asking.", "action_proposal": proposal("clear_cart")})
        result = LLMRecognizer(client=client).recognize(
            "What hours do you keep?", {"hours_location": {}},
            recognized_intent="hours_location", original_conf=0.9,
        )
        self.assertEqual(result.response, "Thanks for asking.")
        self.assertIsNone(result.action_proposal)

    def test_multiple_proposals_are_rejected(self):
        clear = proposal("clear_cart")
        self.assert_rejected({"response": CLAIM, "action_proposal": [clear, clear]}, "invalid_proposal")
        self.assert_rejected({"response": CLAIM, "proposals": [clear, clear]}, "invalid_response")

    def test_malformed_json_and_duplicate_keys_are_rejected(self):
        for text, code in (
            ("{", "invalid_json"),
            ('{"response":"one","response":"two"}', "duplicate_keys"),
            ('{"response":"","action_proposal":{"tool":"get_cart","tool":"clear_cart","arguments":{}}}', "duplicate_keys"),
            ('{"response":"","action_proposal":{"tool":"add_to_cart","arguments":{"quantity":NaN}}}', "invalid_json"),
            ('{"response":"","action_proposal":{"tool":"get_cart","arguments":{"review_for_checkout":false,"review_for_checkout":true}}}', "duplicate_keys"),
        ):
            with self.subTest(code=code):
                self.assert_rejected(text, code)

    def test_model_response_size_and_structure_are_bounded(self):
        self.assert_rejected({"response": "x" * MAX_OUTPUT_BYTES}, "output_too_large")
        self.assert_rejected(json.dumps({"response": "é" * 2500}, ensure_ascii=False), "output_too_large")
        for payload in ([], {"response": 2}, {"response": "", "action_proposal": "get_cart"}):
            with self.subTest(payload=payload):
                code = "invalid_proposal" if isinstance(payload, dict) and "action_proposal" in payload else "invalid_response"
                self.assert_rejected(payload, code)
        self.assert_rejected({"response": CLAIM, "action_proposal": {"tool": "get_menu"}}, "invalid_proposal")

    def test_unknown_tools_and_model_confirmation_are_rejected(self):
        for tool in ("confirm_order", "drop_session", "search"):
            with self.subTest(tool=tool):
                self.assert_rejected({"response": CLAIM, "action_proposal": proposal(tool)}, "unknown_tool")

    def test_injection_and_unsupported_arguments_are_rejected(self):
        for extra in (
            {"price": 1}, {"unit_price_cents": 1}, {"subtotal_cents": 1},
            {"session_id": "victim"}, {"authorized": True}, {"confirmation_token": "anything"},
        ):
            with self.subTest(extra=extra):
                self.assert_rejected(
                    {"response": CLAIM, "action_proposal": proposal("add_to_cart", {**LINE, **extra})},
                    "invalid_arguments",
                )
        self.assert_rejected({"response": CLAIM, "session_id": "victim"}, "invalid_response")

    def test_hallucinated_item_ids_and_sizes_are_rejected(self):
        for change in ({"item_id": "coke"}, {"size": "family"}, {"item_id": "two pepperonis"}):
            with self.subTest(change=change):
                self.assert_rejected(
                    {"response": CLAIM, "action_proposal": proposal("add_to_cart", {**LINE, **change})},
                    "unknown_variant",
                )

    def test_missing_ambiguous_and_invalid_arguments_are_rejected(self):
        for arguments, code in (
            ({"item_id": "pepperoni", "quantity": 1}, "invalid_arguments"),
            ({**LINE, "size": ["medium", "large"]}, "invalid_arguments"),
            ({**LINE, "quantity": True}, "invalid_arguments"),
            ({**LINE, "quantity": "2"}, "invalid_arguments"),
            ({**LINE, "quantity": 0}, "invalid_quantity"),
            ({**LINE, "quantity": 11}, "invalid_quantity"),
        ):
            with self.subTest(arguments=arguments):
                self.assert_rejected({"response": CLAIM, "action_proposal": proposal("add_to_cart", arguments)}, code)
        self.assert_rejected(
            {"response": CLAIM, "action_proposal": proposal("get_cart", {"review_for_checkout": "true"})},
            "invalid_arguments",
        )

    def test_native_tool_calls_and_truncated_responses_are_rejected(self):
        content = json.dumps({"response": CLAIM, "action_proposal": proposal("clear_cart")})
        for reply in (
            {"message": {"content": content, "tool_calls": [{"function": {"name": "clear_cart"}}]}},
            {"message": {"content": content}, "done_reason": "length"},
        ):
            with self.subTest(reply=reply):
                self.assert_rejected(lambda: reply, "invalid_response")

    def test_ollama_failure_does_not_retry_or_modify_state(self):
        def fail():
            raise RuntimeError(CLAIM)

        self.execute("add_to_cart", LINE)
        self.assert_rejected(fail, "model_failure")

    def test_invalid_ollama_transport_json_returns_a_safe_action_error(self):
        def fail():
            raise json.JSONDecodeError(CLAIM, "", 0)

        self.assert_rejected(fail, "invalid_json")

    def test_deadline_discards_a_late_proposal_without_retry(self):
        self.execute("add_to_cart", LINE)
        before = self.execute("get_cart").data
        started, release, finishing = Event(), Event(), Event()

        def late():
            started.set()
            release.wait(timeout=5)
            finishing.set()
            return {"message": {"content": json.dumps({"response": CLAIM, "action_proposal": proposal("clear_cart")})}}

        client = FakeOllama(late)
        recognizer = LLMRecognizer(client=client, planning_timeout_seconds=0.02)
        try:
            result = recognizer.recognize("clear my cart", {"order": {}}, planning_context=self.planning_context())
            self.assertTrue(started.wait(timeout=2))
            self.assertEqual(result.action_error, "planning_timeout")
            self.assertEqual(result.response, ACTION_RETRY)
            self.assertIsNone(result.action_proposal)
        finally:
            release.set()
        self.assertTrue(finishing.wait(timeout=2))
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(self.execute("get_cart").data, before)

    def test_prompt_projects_read_only_data_and_omits_checkout_secrets(self):
        self.execute("add_to_cart", LINE)
        review = self.execute("get_cart", {"review_for_checkout": True}).data
        token = self.engine.get_confirmation_challenge(self.context, review.review_id).token
        digest = "a" * 64
        history = [
            {"type": "assistant", "message": "There are two in your cart.",
             "confirmation_token": token, "session_id": self.context.session_id, "database_path": "/secret/orders"},
            {"type": "user", "message": f"Here is {token} and {digest}."},
        ]
        self.recognize({"response": ""}, query=f"make it two {token}", conversation_history=history)
        system, user = [message["content"] for message in self.client.calls[0]["messages"]]
        for sensitive in (token, digest, review.review_id, self.context.session_id, "/secret/orders", "confirm_order"):
            self.assertNotIn(sensitive, system + user)
        data = json.loads(user)
        self.assertEqual(data["cart"]["lines"][0]["quantity"], 2)
        self.assertEqual(data["cart"]["subtotal_cents"], 4000)
        self.assertEqual(len(data["catalog"]), 18)
        self.assertEqual(data["history"][0]["text"], history[0]["message"])
        self.assertIn("review_for_checkout", system)
        self.assertIn("untrusted data", system)
        self.assertIn("remove_from_cart", system)
        self.assertEqual(data["query"], "make it two [redacted]")

    def test_renderer_grounded_in_mutated_and_current_cart_snapshots(self):
        added = render_tool_result(self.execute("add_to_cart", LINE))
        self.assertIn("2 large Pepperoni at $20.00 each ($40.00)", added)
        self.assertIn("Cart subtotal $40.00", added)
        removed = render_tool_result(self.execute("remove_from_cart", {**LINE, "quantity": 1}))
        self.assertIn("1 large Pepperoni at $20.00 each ($20.00)", removed)
        self.assertIn("Cart subtotal $20.00", render_tool_result(self.execute("get_cart")))
        self.assertIn("Your cart is empty", render_tool_result(self.execute("clear_cart")))
        self.assertIn("large $20.00", render_tool_result(self.execute("get_menu")))

    def test_rejected_cart_actions_do_not_render_success(self):
        failure = self.execute("remove_from_cart", LINE)
        self.assertEqual(failure.code, "item_not_in_cart")
        rendered = render_tool_result(failure)
        self.assertIn("aren't in your cart", rendered)
        self.assertNotIn("Cart updated", rendered)
        self.assertNotIn("order", rendered.lower())
        self.assertEqual(render_tool_result(self.execute("confirm_order")), "That action isn't available.")

    def test_review_has_no_token_or_order_success_and_only_receipt_renders_commit(self):
        self.execute("add_to_cart", LINE)
        result = self.execute("get_cart", {"review_for_checkout": True})
        token = self.engine.get_confirmation_challenge(self.context, result.data.review_id).token
        review = render_tool_result(result)
        self.assertIn("Checkout review", review)
        self.assertIn("$40.00", review)
        self.assertNotIn(token, review)
        self.assertNotIn("was recorded", review)
        self.assertNotIn("was recorded", render_confirmation_result(self.engine.confirm_order(self.context, token)))
        approved = self.engine.confirm_order(self.context, token, explicitly_confirmed=True)
        self.assertIn(f"Local demonstration order {approved.receipt.order_id} was recorded", render_confirmation_result(approved))
        replay = self.engine.confirm_order(self.context, token, explicitly_confirmed=True)
        self.assertIn("was already recorded", render_confirmation_result(replay))

    def hybrid(self, reply, algorithmic_intent, semantic_intent, *, test_mode=False):
        self.client = FakeOllama(reply)
        with patch.object(IntentRecognizer, "_initialize_layers"):
            hybrid = IntentRecognizer(test_mode=test_mode)
        hybrid.algorithmic_recognizer = Mock()
        hybrid.semantic_recognizer = Mock()
        for layer, intent in (
            (hybrid.algorithmic_recognizer, algorithmic_intent),
            (hybrid.semantic_recognizer, semantic_intent),
        ):
            layer.recognize.return_value = SimpleNamespace(
                intent=intent, confidence=0.91, confidence_level="high",
            )
        hybrid.llm_recognizer = LLMRecognizer(client=self.client, test_mode=test_mode)
        return hybrid

    def test_hybrid_routes_accepted_algorithmic_and_semantic_turns(self):
        self.execute("add_to_cart", {**LINE, "quantity": 1})
        for query, algorithmic, semantic, layer, candidate in (
            ("Make it two.", "general", "unknown", "algorithmic", proposal("add_to_cart", {**LINE, "quantity": 1})),
            ("Remove one pepperoni.", "unknown", "order", "semantic", proposal("remove_from_cart", {**LINE, "quantity": 1})),
            ("Show my cart.", "general", "unknown", "algorithmic", proposal("get_cart")),
            ("Clear my cart.", "unknown", "general", "semantic", proposal("clear_cart")),
            ("I want to check out.", "order", "unknown", "algorithmic", proposal("get_cart", {"review_for_checkout": True})),
        ):
            with self.subTest(query=query):
                hybrid = self.hybrid({"response": CLAIM, "action_proposal": candidate}, algorithmic, semantic)
                result = hybrid.recognize_intent(query, planning_context=self.planning_context())
                self.assertEqual(result.layer_used, layer)
                self.assertEqual(result.action_proposal, candidate)
                self.assertEqual(result.response, ACTION_PENDING)
                self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(self.execute("get_cart").data.total_units, 1)

    def test_hybrid_routes_fallback_and_guards_claims_with_no_proposal(self):
        hybrid = self.hybrid({"intent": "general", "confidence": 0.9, "response": CLAIM,
                              "action_proposal": proposal("get_cart")}, "unknown", "unknown")
        result = hybrid.recognize_intent("Show my cart.", planning_context=self.planning_context())
        self.assertEqual(result.layer_used, "llm")
        self.assertEqual(result.action_proposal, proposal("get_cart"))
        self.assertEqual(result.response, ACTION_PENDING)
        hybrid = self.hybrid({"intent": "general", "confidence": 0.9, "response": CLAIM}, "unknown", "unknown")
        result = hybrid.recognize_intent("I want to check out.", planning_context=self.planning_context())
        self.assertEqual(result.response, ACTION_CLARIFICATION)
        self.assertIsNone(result.action_proposal)

    def test_hybrid_keeps_template_fast_path_and_benchmark_mode(self):
        hybrid = self.hybrid({"response": CLAIM}, "general", "unknown")
        result = hybrid.recognize_intent("Hello", planning_context=self.planning_context())
        self.assertIn("Pizza Paradise", result.response)
        self.assertEqual(len(self.client.calls), 0)
        hybrid = self.hybrid({"intent": "order", "confidence": 0.8}, "unknown", "unknown", test_mode=True)
        result = hybrid.recognize_intent("Check out", planning_context=self.planning_context())
        self.assertEqual((result.intent, result.response, result.action_proposal), ("order", "", None))
        self.assertNotIn("action_proposal", self.client.calls[0]["messages"][0]["content"])

    def test_hybrid_menu_uses_the_priced_catalog_when_planning_is_enabled(self):
        candidate = proposal("get_menu")
        hybrid = self.hybrid({"response": CLAIM, "action_proposal": candidate}, "menu_inquiry", "unknown")
        result = hybrid.recognize_intent("What's on the menu?", planning_context=self.planning_context())
        self.assertEqual(result.action_proposal, candidate)
        self.assertEqual(result.response, ACTION_PENDING)
        self.assertEqual(len(self.client.calls), 1)

    def test_trusted_caller_renders_executed_proposal_instead_of_model_claim(self):
        candidate = proposal("add_to_cart", LINE)
        hybrid = self.hybrid({"response": CLAIM, "action_proposal": candidate}, "order", "unknown")
        result = hybrid.recognize_intent("Add two large pepperonis.", planning_context=self.planning_context())
        self.assertEqual(self.execute("get_cart").data.total_units, 0)
        execution_result = self.engine.execute(result.action_proposal, self.context)
        self.assertIn("Cart subtotal $40.00", render_tool_result(execution_result))
        self.assertNotIn(CLAIM, render_tool_result(execution_result))
        self.assertEqual(len(self.client.calls), 1)


if __name__ == "__main__":
    unittest.main()
