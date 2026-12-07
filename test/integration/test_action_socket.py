"""Shared-handler tests plus real Flask-SocketIO tests when dependencies are installed."""

import base64
import json
import sqlite3
import tempfile
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from action_engine import ActionEngine, Catalog, OrderRepository
from app import _action_engine_enabled, _order_database_path, create_app, generate_tts_audio
from conversation_runtime import ConversationRuntime, SpeechRecognitionBusy
from intentRecognizer.llm import LLMRecognizer


ADD = {"tool": "add_to_cart", "arguments": {"item_id": "pepperoni", "size": "large", "quantity": 2}}
REVIEW = {"tool": "get_cart", "arguments": {"review_for_checkout": True}}
LEGACY = "A conversational reply."


def recognition(action=None, *, action_error=None):
    return SimpleNamespace(
        response=LEGACY, intent="order", confidence_level="high", confidence=0.9,
        layer_used="algorithmic", processing_method="algorithmic",
        action_proposal=action, action_error=action_error,
    )


def to_audio(text):
    return "data:audio/webm;codecs=opus;base64," + base64.b64encode(text.encode()).decode()


def fake_recognize(text, _history, **kwargs):
    if "planning_context" not in kwargs:
        return recognition()
    return recognition({"add": ADD, "review": REVIEW, "confirm order": {"tool": "confirm_order", "arguments": {}}}.get(text))


class RuntimeTests(unittest.TestCase):
    """Exercise the exact application runtime without Flask or any model packages."""

    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.database = Path(directory) / "orders.sqlite3"
        self.orders = OrderRepository(self.database)
        self.now = 100.0
        self.engine = ActionEngine(Catalog(), self.orders, clock=lambda: self.now)
        self.events = []
        self.recognize = Mock(side_effect=fake_recognize)
        self.transcribe = Mock(side_effect=lambda audio: (audio.decode(), 0.9))
        self.speak = Mock(return_value="/static/audio/response.wav")
        self.emitter = lambda event, data, sid: self.events.append((event, data, sid))
        self.runtime = ConversationRuntime(self.recognize, self.transcribe, self.speak, self.emitter, self.engine)
        self.runtime.connect("alice")

    def event(self, name, sid="alice"):
        return next(data for event, data, owner in reversed(self.events) if (event, owner) == (name, sid))

    def text(self, message, sid="alice"):
        self.runtime.handle(sid, "text_input", {"text": message})
        return self.event("text_response", sid)

    def voice(self, message, sid="alice"):
        self.runtime.handle(sid, "voice_input", {"audio": to_audio(message)})
        return self.event("voice_response", sid)

    def challenge(self, sid="alice"):
        self.text("add", sid)
        self.text("review", sid)
        return self.event("checkout_challenge", sid)

    def confirm(self, challenge, sid="alice"):
        return self.runtime.handle(sid, "confirm_checkout", {"token": challenge["token"]})

    def row_count(self):
        with closing(sqlite3.connect(self.database)) as connection:
            return connection.execute("SELECT count(*) FROM orders").fetchone()[0]

    def background(self, fn, *args):
        pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        return pool.submit(fn, *args)

    def test_feature_disabled_keeps_legacy_text_and_response_shape(self):
        runtime = ConversationRuntime(self.recognize, self.transcribe, self.speak, self.emitter)
        runtime.connect("legacy")
        runtime.handle("legacy", "text_input", {"text": " add ", "metadata": True})
        result = self.event("text_response", "legacy")
        self.assertEqual(result["assistant_response"], LEGACY)
        self.assertEqual(result["audio_url"], "/static/audio/response.wav")
        self.assertNotIn("cart", result)
        self.assertNotIn("planning_context", self.recognize.call_args.kwargs)
        self.assertEqual(self.recognize.call_args.args[0], " add ")
        self.assertEqual(len([e for e in self.events if e[2] == "legacy"]), 1)
        self.assertEqual(runtime.handle("legacy", "confirm_checkout", {}).get("code"), "checkout_unavailable")
        runtime.handle("legacy", "clear_history")
        self.assertIsNone(self.event("history_cleared", "legacy"))

    def test_enabled_text_and_voice_share_one_server_priced_cart(self):
        first = self.text("add")
        second = self.voice("add")
        self.assertEqual(first["cart"]["subtotal_cents"], 4000)
        self.assertEqual(second["cart"]["lines"][0]["quantity"], 4)
        self.assertEqual(second["cart"]["subtotal_cents"], 8000)
        self.assertIn("$80.00", second["assistant_response"])
        self.assertEqual(self.event("transcription_result")["text"], "add")
        planning = self.recognize.call_args.kwargs["planning_context"]
        self.assertEqual((planning.cart.revision, planning.cart.total_units, len(planning.menu)), (1, 2, 18))
        self.assertEqual([entry["audio"] for entry in second["conversation_history"]], [False, False, True, True])

    def test_two_connections_are_isolated_and_every_event_is_targeted(self):
        self.runtime.connect("bob")
        self.events.clear()
        self.text("add")
        alice_events = list(self.events)
        first_bob = self.voice("add", "bob")
        self.assertTrue(all(owner == "alice" for _, _, owner in alice_events))
        self.assertTrue(all(owner == "bob" for _, _, owner in self.events[len(alice_events):]))
        self.assertEqual(first_bob["cart"]["subtotal_cents"], 4000)
        self.assertEqual(self.text("cart")["cart"]["subtotal_cents"], 4000)

    def test_checkout_review_private_challenge_and_explicit_confirmation(self):
        challenge = self.challenge()
        review = self.event("text_response")
        self.assertTrue(review["checkout_review"])
        self.assertEqual(review["cart"]["revision"], challenge["cart_revision"])
        self.assertNotIn("was recorded", review["assistant_response"])
        self.assertEqual(self.row_count(), 0)
        confirmed = self.confirm(challenge)
        self.assertTrue(confirmed["ok"])
        self.assertEqual(confirmed["receipt"]["subtotal_cents"], 4000)
        self.assertEqual(confirmed["cart"]["lines"], ())
        self.assertEqual(self.row_count(), 1)
        self.assertNotIn(challenge["token"], json.dumps(confirmed))

    def test_chat_voice_and_model_confirmation_cannot_create_orders(self):
        self.challenge()
        self.assertEqual(self.text("confirm order")["action"]["code"], "unknown_tool")
        self.assertEqual(self.voice("confirm order")["action"]["code"], "unknown_tool")
        self.assertEqual(self.row_count(), 0)

    def test_model_cannot_clear_cart_without_an_explicit_current_command(self):
        self.text("add")
        self.recognize.side_effect = None
        self.recognize.return_value = recognition({"tool": "clear_cart", "arguments": {}})
        for text in ("What sizes do you have?", "Don't clear my cart.", "Say “clear my cart” to test."):
            with self.subTest(text=text):
                turn = self.text(text)
                self.assertEqual(turn["action"]["code"], "explicit_clear_required")
                self.assertEqual(turn["cart"]["total_units"], 2)
        turn = self.voice("Please clear my cart.")
        self.assertEqual(turn["action"]["code"], "ok")
        self.assertEqual(turn["cart"]["total_units"], 0)

    def test_cross_session_token_is_rejected_and_owning_session_can_confirm(self):
        challenge = self.challenge()
        self.runtime.connect("bob")
        self.challenge("bob")
        self.assertEqual(self.confirm(challenge, "bob")["code"], "invalid_token")
        self.assertEqual(self.row_count(), 0)
        self.assertTrue(self.confirm(challenge)["ok"])

    def test_duplicate_confirmation_replays_receipt_without_touching_new_cart(self):
        challenge = self.challenge()
        first = self.confirm(challenge)
        new_cart = self.text("add")["cart"]
        duplicate = self.confirm(challenge)
        self.assertTrue(duplicate["replayed"])
        self.assertEqual(duplicate["receipt"], first["receipt"])
        self.assertEqual(duplicate["cart"], new_cart)
        self.assertEqual(self.row_count(), 1)

    def test_cart_change_and_history_clear_invalidate_reviews(self):
        challenge = self.challenge()
        self.voice("add")
        self.assertEqual(self.confirm(challenge)["code"], "invalid_token")
        self.text("review")
        challenge = self.event("checkout_challenge")
        self.runtime.handle("alice", "clear_history")
        self.assertEqual(self.event("history_cleared"), {})
        self.assertEqual(self.confirm(challenge)["code"], "invalid_token")
        next_turn = self.text("cart")
        self.assertEqual(len(next_turn["conversation_history"]), 2)
        self.assertEqual(next_turn["cart"]["total_units"], 4)

    def test_expiration_and_cancel_return_structured_results(self):
        challenge = self.challenge()
        self.now += 301
        self.assertEqual(self.confirm(challenge)["code"], "confirmation_expired")
        self.text("review")
        replacement = self.event("checkout_challenge")
        self.assertTrue(self.runtime.handle("alice", "cancel_checkout", {})["ok"])
        self.assertEqual(self.confirm(replacement)["code"], "invalid_token")
        self.assertEqual(self.row_count(), 0)

    def test_review_that_expires_during_speech_never_advertises_a_ready_challenge(self):
        self.text("add")

        def delayed_speech(_response):
            self.now += 301
            return "/static/audio/stale.wav"

        self.speak.side_effect = delayed_speech
        result = self.text("review")
        self.assertEqual(result["action"]["code"], "confirmation_expired")
        self.assertIn("checkout review expired", result["assistant_response"])
        self.assertIsNone(result["audio_url"])
        self.assertNotIn("checkout_review", result)
        self.assertFalse(any(event == "checkout_challenge" for event, _, _ in self.events))
        self.assertEqual(result["cart"]["total_units"], 2)

    def test_disconnect_mid_asr_discards_late_transcript_and_response(self):
        entered, release = Event(), Event()

        def slow_asr(_audio):
            entered.set()
            if not release.wait(3):
                raise AssertionError("ASR not released")
            return "add", 0.9

        self.transcribe.side_effect = slow_asr
        future = self.background(self.runtime.handle, "alice", "voice_input", {"audio": to_audio("add")})
        try:
            self.assertTrue(entered.wait(3))
            self.runtime.disconnect("alice")
            self.runtime.connect("alice")
            self.events.clear()
        finally:
            release.set()
        future.result(timeout=3)
        self.assertEqual(self.events, [])
        self.assertEqual(self.recognize.call_count, 0)
        self.assertEqual(self.text("cart")["cart"]["total_units"], 0)

    def test_disconnect_mid_model_discards_late_proposal_for_replaced_connection(self):
        entered, release = Event(), Event()

        def slow_recognizer(*_args, **_kwargs):
            entered.set()
            if not release.wait(3):
                raise AssertionError("recognizer not released")
            return recognition(ADD)

        self.recognize.side_effect = slow_recognizer
        future = self.background(self.runtime.handle, "alice", "text_input", {"text": "add"})
        try:
            self.assertTrue(entered.wait(3))
            self.runtime.disconnect("alice")
            self.runtime.connect("alice")
            self.events.clear()
        finally:
            release.set()
        future.result(timeout=3)
        self.assertEqual(self.events, [])
        self.recognize.side_effect = fake_recognize
        self.assertEqual(self.text("cart")["cart"]["total_units"], 0)

    def test_overlapping_voice_text_and_checkout_do_not_enter_the_same_session_turn(self):
        entered, release = Event(), Event()

        def slow_asr(_audio):
            entered.set()
            if not release.wait(3):
                raise AssertionError("ASR not released")
            return "add", 0.9

        self.transcribe.side_effect = slow_asr
        future = self.background(self.runtime.handle, "alice", "voice_input", {"audio": to_audio("add")})
        try:
            self.assertTrue(entered.wait(3))
            self.runtime.handle("alice", "text_input", {"text": "add"})
            self.assertEqual(self.event("error")["code"], "turn_busy")
            self.assertEqual(self.runtime.handle("alice", "confirm_checkout", {})["code"], "turn_busy")
            self.assertEqual(self.recognize.call_count, 0)
            self.runtime.connect("bob")
            self.assertEqual(self.text("add", "bob")["cart"]["total_units"], 2)
        finally:
            release.set()
        future.result(timeout=3)
        self.assertEqual(self.event("voice_response")["cart"]["total_units"], 2)

    def test_stale_revision_prevents_tool_dispatch_even_if_cart_changes_out_of_band(self):
        context = self.runtime._connections["alice"].context

        def plan(_text, _history, **kwargs):
            self.assertEqual(kwargs["planning_context"].cart.revision, 0)
            self.assertTrue(self.engine.execute(ADD, context).ok)
            return recognition(ADD)

        self.recognize.side_effect = plan
        turn = self.text("add")
        self.assertEqual(turn["action"]["code"], "stale_cart")
        self.assertEqual(turn["cart"]["total_units"], 2)
        self.assertIn("cart changed", turn["assistant_response"])

    def test_model_planning_failure_does_not_mutate_cart(self):
        self.recognize.side_effect = None
        self.recognize.return_value = recognition(action_error="planning_timeout")
        self.recognize.return_value.response = "Your order was recorded."
        self.assertEqual(self.text("add")["action"]["code"], "planning_timeout")
        self.assertEqual(self.event("text_response")["cart"]["total_units"], 0)
        self.assertNotIn("order was recorded", self.event("text_response")["assistant_response"])

    def test_busy_speech_recognition_returns_a_retryable_voice_error(self):
        self.transcribe.side_effect = SpeechRecognitionBusy
        self.runtime.handle("alice", "voice_input", {"audio": to_audio("add")})
        self.assertEqual(self.event("error")["code"], "asr_busy")
        self.assertEqual(self.recognize.call_count, 0)
        self.assertEqual(self.text("cart")["cart"]["total_units"], 0)

    def test_timed_out_planners_cannot_dispatch_late_actions_or_accumulate_workers(self):
        release = Event()
        ollama = Mock()

        def slow_chat(**_kwargs):
            release.wait(3)
            return {"message": {"content": json.dumps({
                "intent": "order", "confidence": 0.9, "response": "", "action_proposal": ADD,
            })}}

        ollama.chat.side_effect = slow_chat
        adapter = LLMRecognizer(client=ollama, planning_timeout_seconds=0.02)

        def plan(text, history, **kwargs):
            result = adapter.recognize(text, {"order": {}}, history, **kwargs)
            return recognition(result.action_proposal, action_error=result.action_error)

        self.recognize.side_effect = plan
        try:
            for _ in range(4):
                self.assertEqual(self.text("add")["action"]["code"], "planning_timeout")
            self.assertEqual(self.text("add")["action"]["code"], "planner_busy")
            self.assertEqual(ollama.chat.call_count, 4)
        finally:
            release.set()
        self.recognize.side_effect = fake_recognize
        self.assertEqual(self.text("cart")["cart"]["total_units"], 0)

    def test_tts_failure_after_action_and_order_preserves_verified_text(self):
        self.speak.side_effect = RuntimeError("failed audio")
        with self.assertLogs("conversation_runtime", level="WARNING"):
            challenge = self.challenge()
            result = self.confirm(challenge)
        self.assertIsNone(self.event("text_response")["audio_url"])
        self.assertTrue(result["ok"])
        self.assertIn("was recorded", result["message"])
        self.assertIsNone(result["audio_url"])
        self.assertEqual(self.row_count(), 1)

    def test_disconnect_during_receipt_speech_drops_ack_but_preserves_committed_order(self):
        challenge = self.challenge()
        entered, release = Event(), Event()

        def slow_speech(_response):
            entered.set()
            if not release.wait(3):
                raise AssertionError("speech not released")
            return None

        self.speak.side_effect = slow_speech
        future = self.background(self.confirm, challenge)
        try:
            self.assertTrue(entered.wait(3))
            self.assertEqual(self.row_count(), 1)
            self.runtime.disconnect("alice")
            self.runtime.connect("alice")
        finally:
            release.set()
        self.assertIsNone(future.result(timeout=3))
        self.assertEqual(self.confirm(challenge)["code"], "invalid_token")
        self.assertEqual(self.row_count(), 1)

    def test_sqlite_failure_returns_retryable_error_without_clearing_cart(self):
        challenge = self.challenge()
        with patch.object(self.orders, "create_order", side_effect=sqlite3.OperationalError):
            failure = self.confirm(challenge)
        self.assertEqual(failure["code"], "persistence_error")
        self.assertEqual(failure["cart"]["total_units"], 2)
        self.assertNotIn("was recorded", failure["message"])
        self.assertEqual(self.row_count(), 0)
        self.assertTrue(self.confirm(challenge)["ok"])

    def test_malformed_events_reject_extra_fields_and_do_not_invoke_models(self):
        for event, payload in (
            ("text_input", []), ("text_input", {"text": "add", "session_id": "bob"}),
            ("voice_input", {"audio": "not base64!"}), ("voice_input", {"audio": None}),
        ):
            self.runtime.handle("alice", event, payload)
            self.assertEqual(self.event("error")["code"], "invalid_payload")
        result = self.runtime.handle("alice", "confirm_checkout", {"token": "x" * 43, "owner": "bob"})
        self.assertEqual(result["code"], "invalid_payload")
        self.assertEqual(self.recognize.call_count, 0)
        self.assertEqual(self.transcribe.call_count, 0)
        self.assertEqual(self.row_count(), 0)

    def test_token_stays_out_of_history_actual_planning_prompt_logs_and_speech(self):
        challenge = self.challenge()
        token = challenge["token"]
        ollama = Mock()
        ollama.chat.return_value = {
            "message": {"content": json.dumps({"intent": "order", "confidence": 0.9, "response": ""})}
        }
        adapter = LLMRecognizer(client=ollama)

        def plan(text, history, **kwargs):
            plan = adapter.recognize(text, {"order": {}}, history, **kwargs)
            result = recognition(plan.action_proposal, action_error=plan.action_error)
            result.response = plan.response
            return result

        self.recognize.side_effect = plan
        self.speak.side_effect = RuntimeError(token)
        with self.assertLogs("conversation_runtime", level="WARNING") as logs:
            turn = self.voice(f"Review prefix{token}suffix")
        self.assertNotIn(token, json.dumps(turn))
        self.assertNotIn(token, repr(self.recognize.call_args))
        self.assertNotIn(token, repr(ollama.chat.call_args))
        self.assertNotIn(token, repr(logs.output))
        self.assertNotIn(token, repr(self.speak.call_args_list))
        self.assertEqual(
            [(event, owner) for event, data, owner in self.events if token in json.dumps(data)],
            [("checkout_challenge", "alice")],
        )

    def test_disconnect_removes_all_connection_state(self):
        challenge = self.challenge()
        self.runtime.disconnect("alice")
        self.assertNotIn("alice", self.runtime._connections)
        self.assertIsNone(self.confirm(challenge))
        self.runtime.connect("alice")
        self.assertEqual(self.confirm(challenge)["code"], "invalid_token")
        self.assertEqual(self.text("cart")["cart"]["total_units"], 0)

    def test_action_audio_is_private_bounded_and_excluded_from_history(self):
        tts = Mock()
        paths = []

        def synthesize(*, text, output_filename):
            path = Path(output_filename)
            paths.append(path)
            path.write_bytes(b"RIFF-demo-wave")
            return str(path)

        tts.generate_speech.side_effect = synthesize
        runtime = ConversationRuntime(
            self.recognize, self.transcribe,
            lambda response: generate_tts_audio(tts, response, private=True), self.emitter, self.engine,
        )
        runtime.connect("private-audio")
        runtime.handle("private-audio", "text_input", {"text": "add"})
        result = self.event("text_response", "private-audio")
        audio = result["audio_url"]
        self.assertEqual(audio, "data:audio/wav;base64," + base64.b64encode(b"RIFF-demo-wave").decode())
        self.assertIsNone(result["conversation_history"][-1]["audio_url"])
        self.assertTrue(all(owner == "private-audio" for _, data, owner in self.events if audio in json.dumps(data)))
        self.assertTrue(all(path.is_absolute() and not path.parent.exists() for path in paths))
        with patch("app.MAX_PRIVATE_AUDIO_BYTES", 3):
            self.assertIsNone(generate_tts_audio(tts, "verification", private=True))
        self.assertTrue(all(not path.exists() for path in paths))


class StartupConfigurationTests(unittest.TestCase):
    def test_flag_defaults_to_off_and_rejects_invalid_values(self):
        self.assertFalse(_action_engine_enabled({}))
        self.assertTrue(_action_engine_enabled({"ACTION_ENGINE_ENABLED": " true "}))
        with self.assertRaisesRegex(ValueError, "ACTION_ENGINE_ENABLED"):
            _action_engine_enabled({"ACTION_ENGINE_ENABLED": "yes"})

    def test_database_path_stays_outside_static_and_tracked_directories(self):
        with tempfile.TemporaryDirectory() as directory, patch("app.APP_ROOT", Path(directory)):
            default = _order_database_path({})
            self.assertEqual(default, Path(directory) / ".action-engine" / "orders.sqlite3")
            for path in ("static/audio/orders.sqlite3", "orders.sqlite3", ":memory:", ""):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    _order_database_path({"ACTION_ENGINE_DB_PATH": path})
            (Path(directory) / ".action-engine").mkdir()
            (Path(directory) / ".action-engine" / "link.sqlite3").symlink_to(
                Path(directory) / "static" / "orders.sqlite3"
            )
            with self.assertRaisesRegex(ValueError, "outside static"):
                _order_database_path({"ACTION_ENGINE_DB_PATH": ".action-engine/link.sqlite3"})


_MISSING = [name for name in ("flask", "flask_socketio", "flask_cors") if find_spec(name) is None]


@unittest.skipIf(_MISSING, f"Flask-SocketIO transport dependencies unavailable: {', '.join(_MISSING)}")
class SocketTransportTests(unittest.TestCase):
    """Run the production event registration and Socket.IO routing with fake services."""

    def setup_app(self, enabled=True, tts=None):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.db = Path(temporary) / "orders.sqlite3"
        self.recognizer = Mock()
        self.recognizer.recognize_intent.side_effect = fake_recognize
        asr = Mock()
        asr.transcribe_audio_data.side_effect = lambda audio: (audio.decode(), 0.9)
        app = create_app(
            environ={"SECRET_KEY": "test", "ACTION_ENGINE_ENABLED": str(enabled).lower(),
                     "ACTION_ENGINE_DB_PATH": str(self.db)},
            recognizer=self.recognizer, asr_service=asr, tts_service=tts,
        )
        self.socketio = app.extensions["socketio"]
        return app

    def clients(self, app):
        clients = [self.socketio.test_client(app) for _ in range(2)]
        for client in clients:
            self.addCleanup(lambda connection=client: connection.is_connected() and connection.disconnect())
        return clients

    @staticmethod
    def pop(client):
        return {entry["name"]: entry["args"][0] for entry in client.get_received()}

    def test_disabled_app_never_creates_database_and_serves_legacy_turn(self):
        app = self.setup_app(False)
        alice, _ = self.clients(app)
        self.assertEqual(self.pop(alice), {})
        alice.emit("text_input", {"text": "add"})
        result = self.pop(alice)["text_response"]
        self.assertEqual(result["assistant_response"], LEGACY)
        self.assertNotIn("cart", result)
        self.assertFalse(self.db.exists())

    def test_real_voice_text_isolation_private_challenge_and_confirmation_ack(self):
        tts = Mock()
        tts.generate_speech.side_effect = RuntimeError("unavailable")
        app = self.setup_app(tts=tts)
        alice, bob = self.clients(app)
        self.assertEqual(self.socketio.async_mode, "threading")
        self.assertEqual(self.pop(alice)["action_state"]["cart"]["total_units"], 0)
        self.assertEqual(self.pop(bob)["action_state"]["cart"]["total_units"], 0)
        alice.emit("text_input", {"text": "add"})
        self.assertEqual(self.pop(alice)["text_response"]["cart"]["total_units"], 2)
        self.assertEqual(self.pop(bob), {})
        alice.emit("voice_input", {"audio": to_audio("review")})
        responses = self.pop(alice)
        self.assertEqual(responses["voice_response"]["cart"]["total_units"], 2)
        self.assertIsNone(responses["voice_response"]["audio_url"])
        challenge = {"token": responses["checkout_challenge"]["token"]}
        self.assertNotIn(challenge["token"], json.dumps(responses["voice_response"]))
        self.assertEqual(self.pop(bob), {})
        bob.emit("text_input", {"text": "add"})
        self.assertEqual(self.pop(bob)["text_response"]["cart"]["total_units"], 2)
        self.assertEqual(bob.emit("confirm_checkout", challenge, callback=True)["code"], "invalid_token")
        committed = alice.emit("confirm_checkout", challenge, callback=True)
        duplicate = alice.emit("confirm_checkout", challenge, callback=True)
        self.assertEqual(committed["receipt"], duplicate["receipt"])
        self.assertIsNone(committed["audio_url"])
        self.assertTrue(duplicate["replayed"])
        self.assertEqual(self.pop(bob), {})

    def test_real_history_clear_and_malformed_events_invalidate_review(self):
        app = self.setup_app()
        alice, _ = self.clients(app)
        self.pop(alice)
        alice.emit("text_input", {"text": "add", "session_id": "browser-supplied"})
        self.assertEqual(self.pop(alice)["error"]["code"], "invalid_payload")
        alice.emit("voice_input", {"audio": to_audio("add")})
        self.pop(alice)
        alice.emit("text_input", {"text": "review"})
        token = self.pop(alice)["checkout_challenge"]["token"]
        alice.emit("clear_history")
        self.assertIn("history_cleared", self.pop(alice))
        self.assertEqual(alice.emit("confirm_checkout", {"token": token}, callback=True)["code"], "invalid_token")

    def test_real_private_audio_reaches_only_the_owning_turn_and_receipt(self):
        generated_audio = []
        tts = Mock()

        def synthesize(*, text, output_filename):
            path = Path(output_filename)
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\x00\x00" * 80)
            generated_audio.append((path, path.read_bytes()))
            return str(path)

        def assert_private_audio(payload):
            path, data = generated_audio[-1]
            self.assertEqual(payload["audio_url"], "data:audio/wav;base64," + base64.b64encode(data).decode())
            self.assertFalse(path.exists())
            self.assertEqual(self.pop(bob), {})

        tts.generate_speech.side_effect = synthesize
        app = self.setup_app(tts=tts)
        alice, bob = self.clients(app)
        self.pop(alice)
        self.pop(bob)
        alice.emit("text_input", {"text": "add"})
        turn = self.pop(alice)["text_response"]
        assert_private_audio(turn)
        self.assertIsNone(turn["conversation_history"][-1]["audio_url"])
        alice.emit("voice_input", {"audio": to_audio("review")})
        review = self.pop(alice)
        assert_private_audio(review["voice_response"])
        token = review["checkout_challenge"]["token"]
        receipt = alice.emit("confirm_checkout", {"token": token}, callback=True)
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["receipt"]["subtotal_cents"], 4000)
        assert_private_audio(receipt)
        self.assertEqual(len(generated_audio), 3)

    def test_action_enabled_rejects_cross_origin_socket_handshake(self):
        app = self.setup_app()
        response = app.test_client().get(
            "/socket.io/?EIO=4&transport=polling",
            headers={"Origin": "https://untrusted.example"},
        )
        self.assertEqual(response.status_code, 400)
        with tempfile.TemporaryDirectory() as directory:
            app.static_folder = directory
            (Path(directory) / "database.sqlite3").symlink_to(self.db)
            self.assertEqual(app.test_client().get("/static/database.sqlite3").status_code, 404)


if __name__ == "__main__":
    unittest.main()
