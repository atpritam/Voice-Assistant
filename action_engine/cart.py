"""Connection-local carts with atomic mutations and immutable snapshots."""

from dataclasses import dataclass, field
from threading import Lock
from typing import Literal

from .catalog import Catalog, MenuVariant

MAX_VARIANT_QUANTITY = 10
MAX_CART_QUANTITY = 30

CartErrorCode = Literal[
    "unknown_variant",
    "invalid_quantity",
    "variant_limit_exceeded",
    "cart_limit_exceeded",
    "item_not_in_cart",
    "insufficient_quantity",
]


class CartError(ValueError):
    def __init__(self, code: CartErrorCode):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, slots=True)
class CartLine:
    item_id: str
    display_name: str
    size: str
    quantity: int
    unit_price_cents: int
    subtotal_cents: int


@dataclass(frozen=True, slots=True)
class CartSnapshot:
    revision: int
    lines: tuple[CartLine, ...]
    total_units: int
    subtotal_cents: int


EMPTY_CART = CartSnapshot(revision=0, lines=(), total_units=0, subtotal_cents=0)


@dataclass(slots=True)
class _Cart:
    revision: int = 0
    quantities: dict[MenuVariant, int] = field(default_factory=dict)

    def snapshot(self) -> CartSnapshot:
        lines = tuple(
            CartLine(
                item_id=variant.item_id,
                display_name=variant.display_name,
                size=variant.size,
                quantity=quantity,
                unit_price_cents=variant.unit_price_cents,
                subtotal_cents=quantity * variant.unit_price_cents,
            )
            for variant, quantity in self.quantities.items()
        )
        return CartSnapshot(
            revision=self.revision,
            lines=lines,
            total_units=sum(line.quantity for line in lines),
            subtotal_cents=sum(line.subtotal_cents for line in lines),
        )


class CartService:
    def __init__(self, catalog: Catalog):
        self._catalog = catalog
        self._carts: dict[str, _Cart] = {}
        self._lock = Lock()

    def get_cart(self, session_id: str) -> CartSnapshot:
        with self._lock:
            cart = self._carts.get(session_id)
            return EMPTY_CART if cart is None else cart.snapshot()

    def add_to_cart(
        self, session_id: str, *, item_id: str, size: str, quantity: int
    ) -> CartSnapshot:
        variant = self._validate_line(item_id, size, quantity)
        with self._lock:
            cart = self._carts.get(session_id)
            if cart is None:
                cart = _Cart()
            new_quantity = cart.quantities.get(variant, 0) + quantity
            if new_quantity > MAX_VARIANT_QUANTITY:
                raise CartError("variant_limit_exceeded")
            if sum(cart.quantities.values()) + quantity > MAX_CART_QUANTITY:
                raise CartError("cart_limit_exceeded")
            cart.quantities[variant] = new_quantity
            cart.revision += 1
            self._carts[session_id] = cart
            return cart.snapshot()

    def remove_from_cart(
        self, session_id: str, *, item_id: str, size: str, quantity: int
    ) -> CartSnapshot:
        variant = self._validate_line(item_id, size, quantity)
        with self._lock:
            cart = self._carts.get(session_id)
            if cart is None or variant not in cart.quantities:
                raise CartError("item_not_in_cart")
            remaining = cart.quantities[variant] - quantity
            if remaining < 0:
                raise CartError("insufficient_quantity")
            if remaining:
                cart.quantities[variant] = remaining
            else:
                del cart.quantities[variant]
            cart.revision += 1
            return cart.snapshot()

    def clear_cart(self, session_id: str) -> CartSnapshot:
        with self._lock:
            cart = self._carts.get(session_id)
            if cart is None:
                return EMPTY_CART
            if cart.quantities:
                cart.quantities.clear()
                cart.revision += 1
            return cart.snapshot()

    def drop_session(self, session_id: str) -> None:
        with self._lock:
            self._carts.pop(session_id, None)

    def _validate_line(self, item_id: str, size: str, quantity: int) -> MenuVariant:
        if type(quantity) is not int or not 1 <= quantity <= MAX_VARIANT_QUANTITY:
            raise CartError("invalid_quantity")
        variant = self._catalog.get_variant(item_id, size)
        if variant is None:
            raise CartError("unknown_variant")
        return variant
