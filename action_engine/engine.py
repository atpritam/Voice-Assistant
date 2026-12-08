"""Allowlisted tool dispatch for one untrusted proposal per request."""

import logging
from _thread import LockType
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Callable, Literal
from uuid import uuid4

from .cart import EMPTY_CART, CartError, CartErrorCode, CartService, CartSnapshot
from .catalog import Catalog, MenuVariant
from .checkout import (
    CheckoutReview,
    ConfirmationChallenge,
    ConfirmationResult,
    _PendingReview,
    _confirm,
)
from .orders import OrderRepository

logger = logging.getLogger(__name__)

ToolData = tuple[MenuVariant, ...] | CartSnapshot | CheckoutReview
ToolCode = CartErrorCode | Literal[
    "ok", "no_proposal", "invalid_proposal", "unknown_tool", "invalid_arguments",
    "internal_error", "empty_cart", "session_closed", "checkout_unavailable", "stale_cart",
]


@dataclass(slots=True)
class _Session:
    owner: str = field(default_factory=lambda: uuid4().hex)
    lock: LockType = field(default_factory=Lock)
    engine_key: object | None = None
    closed: bool = False
    pending: _PendingReview | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ExecutionContext:
    """Create once per connection and retain server-side for its lifetime."""

    session_id: str
    _session: _Session = field(default_factory=_Session, init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.session_id) is not str or not self.session_id:
            raise ValueError("Execution context requires a server-owned session ID")


@dataclass(frozen=True, slots=True)
class ToolResult:
    code: ToolCode
    tool: str | None = None
    data: ToolData | None = None

    @property
    def ok(self) -> bool:
        return self.code in ("ok", "no_proposal")


@dataclass(frozen=True, slots=True)
class _Tool:
    arguments: dict[str, type]
    handler: Callable[..., ToolData]
    optional: frozenset[str] = frozenset()
    mutates_cart: bool = False


class ActionEngine:
    def __init__(
        self,
        catalog: Catalog,
        orders: OrderRepository | None = None,
        *,
        clock: Callable[[], float] = monotonic,
    ):
        self._catalog = catalog
        self._carts = CartService(catalog)
        self._orders = orders
        self._clock = clock
        self._session_key = object()
        line_arguments = {"item_id": str, "size": str, "quantity": int}
        self._tools = {
            "get_menu": _Tool({}, self._get_menu),
            "add_to_cart": _Tool(line_arguments, self._carts.add_to_cart, mutates_cart=True),
            "remove_from_cart": _Tool(line_arguments, self._carts.remove_from_cart, mutates_cart=True),
            "get_cart": _Tool(
                {"review_for_checkout": bool},
                self._carts.get_cart,
                optional=frozenset({"review_for_checkout"}),
            ),
            "clear_cart": _Tool({}, self._carts.clear_cart, mutates_cart=True),
        }

    def execute(
        self, proposal: object, context: ExecutionContext, *, expected_revision: int | None = None
    ) -> ToolResult:
        """Validate one decoded JSON object, or accept None for an absent proposal."""
        if proposal is None:
            return ToolResult("no_proposal")
        if type(proposal) is not dict or proposal.keys() != {"tool", "arguments"}:
            return ToolResult("invalid_proposal")

        tool_name = proposal["tool"]
        arguments = proposal["arguments"]
        if type(tool_name) is not str or not tool_name or type(arguments) is not dict:
            return ToolResult("invalid_proposal")

        tool = self._tools.get(tool_name)
        if tool is None:
            return ToolResult("unknown_tool")
        required = tool.arguments.keys() - tool.optional
        if not required <= arguments.keys() <= tool.arguments.keys() or any(
            type(value) is not tool.arguments[name] for name, value in arguments.items()
        ):
            return ToolResult("invalid_arguments", tool=tool_name)

        session = context._session
        review_requested = tool_name == "get_cart" and arguments.get("review_for_checkout", False)
        handler_arguments = {} if tool_name == "get_cart" else arguments
        with session.lock:
            if not self._activate(session):
                if tool_name == "get_cart" and not review_requested:
                    return ToolResult("ok", tool=tool_name, data=EMPTY_CART)
                return ToolResult("session_closed", tool=tool_name)
            try:
                if (
                    expected_revision is not None
                    and self._carts.get_cart(session.owner).revision != expected_revision
                ):
                    return ToolResult("stale_cart", tool=tool_name)
                if review_requested:
                    cart = self._carts.get_cart(session.owner)
                    return self._review_cart(session, cart)
                data = tool.handler(session.owner, **handler_arguments)
            except CartError as error:
                return ToolResult(error.code, tool=tool_name)
            except Exception:
                logger.exception("Registered tool %s failed", tool_name)
                return ToolResult("internal_error", tool=tool_name)
            if tool.mutates_cart:
                session.pending = None
            return ToolResult("ok", tool=tool_name, data=data)

    def get_confirmation_challenge(
        self, context: ExecutionContext, review_id: str
    ) -> ConfirmationChallenge | None:
        """Retrieve a matching token through the trusted transport boundary."""
        session = context._session
        with session.lock:
            pending = session.pending
            if (
                session.engine_key is self._session_key
                and not session.closed
                and pending is not None
                and pending.review.review_id == review_id
                and self._clock() < pending.expires_at
            ):
                return pending.challenge
            return None

    def cancel_checkout(self, context: ExecutionContext) -> bool:
        """Cancel the pending review. Committed receipts remain replayable."""
        session = context._session
        with session.lock:
            if session.engine_key is not self._session_key or session.pending is None:
                return False
            session.pending = None
            return True

    def confirm_order(
        self, context: ExecutionContext, token: object = None, *, explicitly_confirmed: bool = False
    ) -> ConfirmationResult:
        """Accept an explicit typed or button confirmation verified by the trusted caller."""
        session = context._session
        with session.lock:
            if session.closed or session.engine_key is not self._session_key:
                return ConfirmationResult("session_closed")
            if explicitly_confirmed is not True:
                return ConfirmationResult("confirmation_required")
            if self._orders is None:
                return ConfirmationResult("checkout_unavailable")

            result = _confirm(
                self._orders, self._carts, session.owner, session.pending, token, self._clock
            )
            if result.receipt is not None:
                current = self._carts.get_cart(session.owner)
                if current.revision == result.receipt.cart_revision:
                    self._carts.clear_cart(session.owner)
                    session.pending = None
            return result

    def drop_session(self, context: ExecutionContext) -> None:
        session = context._session
        with session.lock:
            if session.engine_key is None or session.engine_key is self._session_key:
                session.closed = True
                session.pending = None
                self._carts.drop_session(session.owner)

    def _activate(self, session: _Session) -> bool:
        # All action paths acquire the session lock before accessing the cart service.
        if session.closed:
            return False
        if session.engine_key is None:
            session.engine_key = self._session_key
        return session.engine_key is self._session_key

    def _review_cart(self, session: _Session, cart: CartSnapshot) -> ToolResult:
        if not cart.lines:
            return ToolResult("empty_cart", tool="get_cart")
        if self._orders is None:
            return ToolResult("checkout_unavailable", tool="get_cart")
        session.pending = _PendingReview.create(cart, self._clock())
        return ToolResult("ok", tool="get_cart", data=session.pending.review)

    def _get_menu(self, _session_id: str) -> tuple[MenuVariant, ...]:
        return self._catalog.variants
