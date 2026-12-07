"""Checkout data and trusted confirmation within a guarded session."""

import hashlib
import re
import secrets
import sqlite3
from dataclasses import dataclass, field
from typing import Callable, Literal

from .cart import CartService, CartSnapshot
from .orders import OrderReceipt, OrderRepository

REVIEW_TTL_SECONDS = 300
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")


@dataclass(frozen=True, slots=True)
class CheckoutReview:
    review_id: str
    cart: CartSnapshot


@dataclass(frozen=True, slots=True)
class ConfirmationChallenge:
    """Sensitive payload for delivery through a trusted transport only."""

    review_id: str
    token: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class _PendingReview:
    review: CheckoutReview
    challenge: ConfirmationChallenge = field(repr=False)
    digest: str = field(repr=False)
    expires_at: float

    @classmethod
    def create(cls, cart: CartSnapshot, now: float) -> "_PendingReview":
        review = CheckoutReview(secrets.token_hex(16), cart)
        token = secrets.token_urlsafe(32)
        return cls(
            review, ConfirmationChallenge(review.review_id, token),
            _digest(token), now + REVIEW_TTL_SECONDS,
        )


ConfirmationCode = Literal[
    "ok", "confirmation_required", "invalid_token", "confirmation_expired",
    "cart_changed", "session_closed", "checkout_unavailable", "persistence_error",
]


@dataclass(frozen=True, slots=True)
class ConfirmationResult:
    code: ConfirmationCode
    receipt: OrderReceipt | None = None
    replayed: bool = False

    @property
    def ok(self) -> bool:
        return self.code == "ok"


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def _confirm(
    orders: OrderRepository,
    carts: CartService,
    owner: str,
    pending: _PendingReview | None,
    token: object,
    clock: Callable[[], float],
) -> ConfirmationResult:
    """Resolve a receipt or commit the pending snapshot with the session lock held."""
    if type(token) is not str or not TOKEN_PATTERN.fullmatch(token):
        return ConfirmationResult("invalid_token")
    digest = _digest(token)

    try:
        receipt = orders.find_receipt(owner, digest)
    except sqlite3.Error:
        return ConfirmationResult("persistence_error")
    if receipt is not None:
        return ConfirmationResult("ok", receipt, replayed=True)

    if pending is None or not secrets.compare_digest(pending.digest, digest):
        return ConfirmationResult("invalid_token")
    if clock() >= pending.expires_at:
        return ConfirmationResult("confirmation_expired")
    snapshot = pending.review.cart
    if not snapshot.lines or carts.get_cart(owner) != snapshot:
        return ConfirmationResult("cart_changed")

    try:
        receipt = orders.create_order(owner, digest, snapshot)
    except sqlite3.Error:
        # A failed commit response may hide a durable row. Use a fresh connection.
        try:
            receipt = orders.find_receipt(owner, digest)
        except sqlite3.Error:
            return ConfirmationResult("persistence_error")
        if receipt is None:
            return ConfirmationResult("persistence_error")
        return ConfirmationResult("ok", receipt, replayed=True)
    return ConfirmationResult("ok", receipt)
