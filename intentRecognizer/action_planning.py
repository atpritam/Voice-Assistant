"""Bounded, proposal-only business planning for the Ollama intent layer."""

import json
import math
import re
from concurrent.futures import Future
from dataclasses import dataclass
from threading import BoundedSemaphore, Thread
from time import monotonic
from typing import Callable, TypedDict, TypeVar

from action_engine import CartSnapshot, MenuVariant
from action_engine.cart import MAX_VARIANT_QUANTITY

PLANNING_TIMEOUT_SECONDS = 20.0
MAX_OUTPUT_BYTES = 4096
MAX_OUTPUT_TOKENS = 384
ACTION_CLARIFICATION = "What would you like to do? For a cart change, please specify the pizza, size, and quantity."
ACTION_PENDING = "I can review that request."
ACTION_RETRY = "I couldn't process that request. Please try again."

TOOL_ARGUMENTS = {
    "get_menu": {},
    "add_to_cart": {"item_id": str, "size": str, "quantity": int},
    "remove_from_cart": {"item_id": str, "size": str, "quantity": int},
    "get_cart": {"review_for_checkout": bool},
    "clear_cart": {},
}

ACTION_WORDS = re.compile(
    r"\b(?:cart|basket|check\s*out|checkout|place (?:my|the|an) order|"
    r"confirm (?:my |the )?order|(?:show|view) (?:me )?(?:the |your )?menu|"
    r"add|remove|cancel|make (?:it|that)|change (?:it|that)|"
    r"instead|one more|another one)\b", re.IGNORECASE
)


class ActionProposal(TypedDict):
    tool: str
    arguments: dict[str, str | int | bool]


@dataclass(frozen=True, slots=True)
class PlanningContext:
    """Only catalog variants and a read-only cart snapshot cross into planning."""

    menu: tuple[MenuVariant, ...]
    cart: CartSnapshot


class PlanningError(ValueError):
    """A safe error code. Model-supplied content stays outside error details."""

    @property
    def code(self) -> str:
        return self.args[0]


def needs_action_response(query: str, intent: str | None = None) -> bool:
    return intent in ("order", "menu_inquiry") or ACTION_WORDS.search(query) is not None


def planning_failure_message(code: str) -> str:
    if code in ("invalid_arguments", "invalid_quantity", "unknown_variant"):
        return ACTION_CLARIFICATION
    return ACTION_RETRY


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise PlanningError("duplicate_keys")
        result[key] = value
    return result


def _reject_constant(_value: str):
    raise PlanningError("invalid_json")


def parse_action_response(
    text: str, *, classify: bool, valid_intents: list[str], context: PlanningContext
) -> dict:
    """Validate the strict action envelope without dispatching any tool."""
    if type(text) is not str:
        raise PlanningError("invalid_json")
    if len(text) > MAX_OUTPUT_BYTES:
        raise PlanningError("output_too_large")
    try:
        if len(text.encode("utf-8")) > MAX_OUTPUT_BYTES:
            raise PlanningError("output_too_large")
        result = json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except (json.JSONDecodeError, UnicodeError, RecursionError) as error:
        raise PlanningError("invalid_json") from error

    required = {"response", "intent", "confidence"} if classify else {"response"}
    allowed = required | {"action_proposal"}
    if classify:
        allowed.add("explanation")
    if type(result) is not dict or not required <= result.keys() <= allowed:
        raise PlanningError("invalid_response")
    if type(result["response"]) is not str:
        raise PlanningError("invalid_response")
    if classify:
        confidence = result["confidence"]
        if (
            type(result["intent"]) is not str
            or result["intent"] not in (*valid_intents, "unknown")
            or type(confidence) not in (int, float)
            or not 0 <= confidence <= 1
            or type(result.get("explanation", "")) is not str
        ):
            raise PlanningError("invalid_response")

    proposal = result.get("action_proposal")
    if proposal is not None:
        _validate_proposal(proposal, context)
    return result


def _validate_proposal(proposal: object, context: PlanningContext) -> None:
    if type(proposal) is not dict or proposal.keys() != {"tool", "arguments"}:
        raise PlanningError("invalid_proposal")
    tool, arguments = proposal["tool"], proposal["arguments"]
    if type(tool) is not str or type(arguments) is not dict:
        raise PlanningError("invalid_proposal")
    schema = TOOL_ARGUMENTS.get(tool)
    if schema is None:
        raise PlanningError("unknown_tool")
    required = set() if tool == "get_cart" else schema.keys()
    if (
        not required <= arguments.keys() <= schema.keys()
        or any(type(value) is not schema[key] for key, value in arguments.items())
    ):
        raise PlanningError("invalid_arguments")
    if tool in ("add_to_cart", "remove_from_cart"):
        if not 1 <= arguments["quantity"] <= MAX_VARIANT_QUANTITY:
            raise PlanningError("invalid_quantity")
        if not any(
            (variant.item_id, variant.size) == (arguments["item_id"], arguments["size"])
            for variant in context.menu
        ):
            raise PlanningError("unknown_variant")


_T = TypeVar("_T")


class PlanningDeadline:
    """Give the caller a total budget without queueing work behind slow requests."""

    def __init__(self, seconds: float):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Planning deadline must be positive and finite")
        self.seconds = seconds
        self._workers = BoundedSemaphore(4)

    def call(self, request: Callable[[], _T]) -> _T:
        deadline = monotonic() + self.seconds
        if not self._workers.acquire(blocking=False):
            raise PlanningError("planner_busy")
        result: Future[_T] = Future()

        def run() -> None:
            try:
                result.set_result(request())
            except Exception as error:
                result.set_exception(error)
            finally:
                self._workers.release()

        try:
            Thread(target=run, name="ollama-planning", daemon=True).start()
        except RuntimeError:
            self._workers.release()
            raise
        try:
            response = result.result(timeout=max(0, deadline - monotonic()))
        except TimeoutError:
            raise PlanningError("planning_timeout") from None
        if monotonic() >= deadline:
            raise PlanningError("planning_timeout")
        return response
