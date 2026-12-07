"""Shared conversation turns and session boundaries for the Socket.IO adapter."""

import base64
import binascii
import logging
import re
import time
from _thread import LockType
from dataclasses import asdict, dataclass, field
from threading import Lock
from typing import Callable

from action_engine import ActionEngine, CheckoutReview, ExecutionContext
from action_engine.checkout import TOKEN_PATTERN
from action_engine.rendering import render_confirmation_result, render_tool_result
from intentRecognizer.action_planning import PlanningContext, planning_failure_message
from intentRecognizer.llm.templates import redact_action_secrets

logger = logging.getLogger(__name__)
MAX_HISTORY = 50
MAX_ACTION_TEXT = 2000
MAX_AUDIO_PAYLOAD = 10**7
GET_CART = {"tool": "get_cart", "arguments": {}}
GET_MENU = {"tool": "get_menu", "arguments": {}}
CHECKOUT_EVENTS = {"confirm_checkout", "cancel_checkout"}
BUSY_MESSAGE = "A request is already in progress. Please try again when it finishes."
CLEAR_CART_COMMAND = re.compile(
    r"(?:please\s+)?(?:(?:can|could|would) you\s+)?"
    r"(?:clear|empty)\s+(?:(?:my|the)\s+)?(?:cart|basket)(?:\s+please)?[.!?]*",
    re.IGNORECASE,
)


class SpeechRecognitionBusy(Exception):
    """The shared voice model is already handling another connection."""


@dataclass
class _Connection:
    sid: str
    context: ExecutionContext | None
    lock: LockType = field(default_factory=Lock)
    history: list[dict] = field(default_factory=list)
    busy: bool = False
    closed: bool = False


class ConversationRuntime:
    def __init__(
        self, recognize: Callable, transcribe: Callable | None,
        speak: Callable, emit: Callable, engine: ActionEngine | None = None,
    ):
        self._recognize = recognize
        self._transcribe = transcribe
        self._speak = speak
        self._emit = emit
        self._engine = engine
        self._connections: dict[str, _Connection] = {}
        self._connections_lock = Lock()

    def connect(self, sid: str) -> None:
        connection = _Connection(sid, ExecutionContext(sid) if self._engine else None)
        while True:
            with self._connections_lock:
                previous = self._connections.get(sid)
                if previous is None:
                    self._connections[sid] = connection
                    break
            self._close(previous)
        if self._engine:
            with connection.lock:
                if not connection.closed:
                    self._emit("action_state", {"cart": asdict(self._cart(connection))}, sid)

    def disconnect(self, sid: str) -> None:
        with self._connections_lock:
            connection = self._connections.get(sid)
        if connection is not None:
            self._close(connection)

    def _close(self, connection: _Connection) -> None:
        with connection.lock:
            with self._connections_lock:
                if self._connections.get(connection.sid) is connection:
                    del self._connections[connection.sid]
            connection.closed = True
            connection.history.clear()
            if self._engine:
                self._engine.drop_session(connection.context)

    def handle(self, sid: str, event: str, payload: object = None) -> dict | None:
        """Handle one incoming event. Checkout events return private acknowledgements."""
        with self._connections_lock:
            connection = self._connections.get(sid)
        if connection is None:
            return None
        if event in CHECKOUT_EVENTS and self._engine is None:
            return {"ok": False, "code": "checkout_unavailable", "message": "Checkout is unavailable."}

        # Enabled mode uses native Socket.IO threads. Admit only one turn per connection.
        # A busy reply is sent without waiting for a checkout transaction.
        if self._engine:
            if not connection.lock.acquire(blocking=False):
                return self._busy(connection, event)
            try:
                if connection.closed:
                    return None
                busy = connection.busy
                if not busy:
                    connection.busy = True
            finally:
                connection.lock.release()
            if busy:
                return self._busy(connection, event)

        try:
            if event == "text_input":
                text = self._field(payload, "text", strict=self._engine is not None)
                if not text:
                    self._error(connection, event, "invalid_payload", "Send a nonempty text message.")
                elif self._engine and len(text) > MAX_ACTION_TEXT:
                    self._error(connection, event, "invalid_payload", "Please send a shorter message.")
                else:
                    self._process_turn(connection, text, is_audio=False)
            elif event == "voice_input":
                self._voice_turn(connection, payload)
            elif event == "clear_history":
                if not self._empty_payload(payload):
                    self._error(connection, event, "invalid_payload", "History clear takes no fields.")
                elif self._clear_history(connection):
                    self._publish(connection, "history_cleared", {} if self._engine else None)
            elif event == "cancel_checkout":
                return self._cancel_checkout(connection, payload)
            elif event == "confirm_checkout":
                return self._confirm_checkout(connection, payload)
        except Exception:
            # Transport errors never contain client input, model output, or tokens.
            logger.warning("Conversation event processing failed")
            if event in CHECKOUT_EVENTS:
                return self._checkout_ack(connection, "internal_error", "Checkout couldn't be processed. Try again.")
            self._error(connection, event, "internal_error", "Message processing failed. Please try again.")
        finally:
            if self._engine:
                with connection.lock:
                    connection.busy = False
        return None

    def _busy(self, connection: _Connection, event: str) -> dict | None:
        # If confirmation owns the connection lock, never wait for it to send this reply.
        with self._connections_lock:
            if self._connections.get(connection.sid) is not connection:
                return None
            if event in CHECKOUT_EVENTS:
                return {"ok": False, "code": "turn_busy", "message": BUSY_MESSAGE}
            self._emit("error", {"code": "turn_busy", "message": BUSY_MESSAGE, "source": event}, connection.sid)
        return None

    @staticmethod
    def _field(payload: object, key: str, *, strict=True) -> str | None:
        if type(payload) is dict and (not strict or payload.keys() == {key}) and type(payload.get(key)) is str:
            return payload[key].strip() if strict else payload[key]
        return None

    @staticmethod
    def _empty_payload(payload: object) -> bool:
        return payload is None or (type(payload) is dict and not payload)

    def _voice_turn(self, connection: _Connection, payload: object) -> None:
        if self._transcribe is None:
            self._error(connection, "voice_input", "asr_unavailable", "Speech recognition is unavailable.")
            return
        data = self._field(payload, "audio", strict=self._engine is not None)
        try:
            if not data or len(data) > MAX_AUDIO_PAYLOAD:
                raise ValueError
            if "," in data:
                header, data = data.split(",", 1)
                if not (header.startswith("data:audio/") and header.endswith(";base64")):
                    raise ValueError
            audio = base64.b64decode(data, validate=True)
            if not audio:
                raise ValueError
        except (ValueError, binascii.Error):
            self._error(connection, "voice_input", "invalid_payload", "Send valid base64 audio.")
            return
        if not self._publish(connection, "transcription_status", {"status": "processing"}):
            return
        try:
            text, confidence = self._transcribe(audio)
        except SpeechRecognitionBusy:
            self._error(connection, "voice_input", "asr_busy", "Speech recognition is busy. Please try again.")
            return
        if not text:
            self._publish(connection, "transcription_result", {
                "text": "", "confidence": 0.0, "error": "No speech detected",
            })
            return
        if self._engine and len(text) > MAX_ACTION_TEXT:
            self._publish(connection, "transcription_result", {
                "text": "", "confidence": 0.0, "error": "Please record a shorter request.",
            })
            return
        safe_text = redact_action_secrets(text) if self._engine else text
        if self._publish(connection, "transcription_result", {"text": safe_text, "confidence": confidence}):
            self._process_turn(connection, safe_text, is_audio=True)

    def _process_turn(self, connection: _Connection, text: str, *, is_audio: bool) -> None:
        with connection.lock:
            if connection.closed:
                return
            if self._engine:
                text = redact_action_secrets(text)
                cart = self._cart(connection)
                menu = self._engine.execute(GET_MENU, connection.context).data
                planning = {"planning_context": PlanningContext(menu, cart)}
            else:
                planning = {}
            self._append(connection, "user", text, is_audio)
            history = list(connection.history)

        intent = self._recognize(text, history, **planning)
        response = intent.response
        result = {}
        review_id = None

        with connection.lock:
            if connection.closed:
                return
            if self._engine:
                if intent.action_error:
                    response = planning_failure_message(intent.action_error)
                    result["action"] = {"tool": None, "code": intent.action_error}
                elif (
                    type(intent.action_proposal) is dict
                    and intent.action_proposal.get("tool") == "clear_cart"
                    and not CLEAR_CART_COMMAND.fullmatch(text)
                ):
                    response = "To empty your cart, say or type “clear my cart.”"
                    result["action"] = {"tool": "clear_cart", "code": "explicit_clear_required"}
                elif intent.action_proposal is not None:
                    execution = self._engine.execute(
                        intent.action_proposal, connection.context, expected_revision=cart.revision
                    )
                    response = render_tool_result(execution)
                    result["action"] = {"tool": execution.tool, "code": execution.code}
                    if execution.ok and isinstance(execution.data, CheckoutReview):
                        review_id = execution.data.review_id
                        result["checkout_review"] = True
                result["cart"] = asdict(self._cart(connection))
                response = redact_action_secrets(response)

        audio_url = self._speech(response)
        challenge = None
        intent_info = {
            "intent": intent.intent, "confidence": intent.confidence_level, "similarity": intent.confidence,
            "layer_used": intent.layer_used, "processing_method": intent.processing_method,
        }
        with connection.lock:
            if connection.closed:
                return
            if review_id:
                challenge = self._engine.get_confirmation_challenge(connection.context, review_id)
                if challenge is None:
                    response = "The checkout review expired. Request a new review."
                    audio_url = None
                    result["action"]["code"] = "confirmation_expired"
                    result.pop("checkout_review", None)
            self._append(connection, "assistant", response, is_audio, {
                **intent_info, "audio_url": None if self._engine else audio_url,
            })
            result.update(user_text=text, assistant_response=response, audio_url=audio_url,
                          intent_info=intent_info, conversation_history=list(connection.history))
            if is_audio:
                result["transcribed_text"] = text
        if self._publish(connection, "voice_response" if is_audio else "text_response", result) and challenge:
            self._publish(connection, "checkout_challenge", {
                "token": challenge.token, "cart_revision": result["cart"]["revision"],
            })

    def _cart(self, connection: _Connection):
        return self._engine.execute(GET_CART, connection.context).data

    def _clear_history(self, connection: _Connection) -> bool:
        with connection.lock:
            if connection.closed:
                return False
            connection.history.clear()
            if self._engine:
                self._engine.cancel_checkout(connection.context)
            return True

    def _cancel_checkout(self, connection: _Connection, payload: object) -> dict | None:
        if not self._empty_payload(payload):
            return self._checkout_ack(connection, "invalid_payload", "Cancellation takes no fields.")
        with connection.lock:
            if connection.closed:
                return None
            canceled = self._engine.cancel_checkout(connection.context)
        message = "Checkout review canceled." if canceled else "There is no pending checkout review to cancel."
        return self._checkout_ack(connection, "ok", message)

    def _confirm_checkout(self, connection: _Connection, payload: object) -> dict | None:
        token = self._field(payload, "token")
        if token is None or not TOKEN_PATTERN.fullmatch(token) or payload["token"] != token:
            return self._checkout_ack(connection, "invalid_payload", "Send a valid checkout challenge.")
        with connection.lock:
            if connection.closed:
                return None
            result = self._engine.confirm_order(connection.context, token, explicitly_confirmed=True)
        reply = render_confirmation_result(result)
        audio_url = self._speech(reply) if result.ok and not result.replayed else None
        receipt = asdict(result.receipt) if result.receipt is not None else None
        return self._checkout_ack(
            connection, result.code, reply, receipt=receipt, replayed=result.replayed, audio_url=audio_url
        )

    def _checkout_ack(self, connection: _Connection, code: str, message: str, **fields) -> dict | None:
        with connection.lock:
            if connection.closed:
                return None
            return {"ok": code == "ok", "code": code, "message": message,
                    "cart": asdict(self._cart(connection)), **fields}

    def _speech(self, response: str) -> str | None:
        try:
            return self._speak(response)
        except Exception:
            logger.warning("Speech synthesis failed")
            return None

    @staticmethod
    def _append(connection: _Connection, role: str, text: str, audio: bool, details: dict | None = None) -> None:
        connection.history.append({
            "type": role, "message": text, "timestamp": int(time.time() * 1000), "audio": audio,
            **(details or {}),
        })
        del connection.history[:-MAX_HISTORY]

    def _publish(self, connection: _Connection, event: str, data: dict | None) -> bool:
        with connection.lock:
            if connection.closed:
                return False
            if self._engine:
                self._emit(event, data, connection.sid)
                return True
        # The legacy async mode may be cooperative. Avoid emitting while holding a native lock.
        self._emit(event, data, connection.sid)
        return True

    def _error(self, connection: _Connection, source: str, code: str, message: str) -> None:
        self._publish(connection, "error", {"source": source, "code": code, "message": message})
