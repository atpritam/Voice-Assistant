"""Server-owned wording for cart actions, checkout reviews, and committed receipts."""

from .cart import CartSnapshot
from .catalog import MenuVariant
from .checkout import CheckoutReview, ConfirmationResult
from .engine import ToolResult

_TOOL_ERRORS = {
    "invalid_proposal": "I couldn't read that cart request. Please try again.",
    "unknown_tool": "That action isn't available.",
    "invalid_arguments": "Please specify the details needed for that action.",
    "unknown_variant": "That pizza and size combination isn't on the menu.",
    "invalid_quantity": "Please choose a quantity from 1 to 10.",
    "variant_limit_exceeded": "The cart can hold up to 10 of each pizza and size.",
    "cart_limit_exceeded": "The cart can hold up to 30 pizzas.",
    "item_not_in_cart": "That pizza and size aren't in your cart.",
    "insufficient_quantity": "Your cart has fewer of that pizza and size than you asked to remove.",
    "empty_cart": "Your cart is empty. Add a pizza before reviewing checkout.",
    "session_closed": "This cart session has ended. Start a new cart to continue.",
    "checkout_unavailable": "Checkout review is currently unavailable.",
    "stale_cart": "Your cart changed while I was planning that action. Please try again.",
}
_CONFIRMATION_ERRORS = {
    "confirmation_required": "Please explicitly confirm the reviewed cart to continue.",
    "invalid_token": "This checkout review is no longer valid. Request a new review.",
    "confirmation_expired": "This checkout review has expired. Request a new review.",
    "cart_changed": "The cart changed. Review the current cart before confirming.",
    "session_closed": "This cart session has ended.",
    "checkout_unavailable": "Checkout is currently unavailable.",
}


def _money(cents: int) -> str:
    dollars, remainder = divmod(cents, 100)
    return f"${dollars}.{remainder:02d}"


def _cart_summary(cart: CartSnapshot) -> str:
    if not cart.lines:
        return "Your cart is empty."
    lines = [
        f"{line.quantity} {line.size} {line.display_name} at {_money(line.unit_price_cents)} each"
        f" ({_money(line.subtotal_cents)})"
        for line in cart.lines
    ]
    return f"{'. '.join(lines)}. Cart subtotal {_money(cart.subtotal_cents)}."


def _menu_summary(menu: tuple[MenuVariant, ...]) -> str:
    items: dict[str, list[str]] = {}
    for variant in menu:
        items.setdefault(variant.display_name, []).append(f"{variant.size} {_money(variant.unit_price_cents)}")
    return ". ".join(f"{name}, {', '.join(prices)}" for name, prices in items.items()) + "."


def render_tool_result(result: ToolResult) -> str:
    """Render only validated engine output. Proposals and model prose aren't inputs."""
    if not result.ok:
        return _TOOL_ERRORS.get(result.code, "I couldn't complete that cart action. Please try again.")
    if isinstance(result.data, CheckoutReview):
        return (
            f"Checkout review. {_cart_summary(result.data.cart)} "
            "Please explicitly confirm this reviewed cart to create a local demonstration order."
        )
    if isinstance(result.data, CartSnapshot):
        prefix = {
            "add_to_cart": "Cart updated. ",
            "remove_from_cart": "Cart updated. ",
            "clear_cart": "Cart cleared. ",
        }.get(result.tool, "")
        return prefix + _cart_summary(result.data)
    if result.tool == "get_menu" and isinstance(result.data, tuple):
        return _menu_summary(result.data)
    return "Please tell me what you would like to do with your cart."


def render_confirmation_result(result: ConfirmationResult) -> str:
    if not result.ok or result.receipt is None:
        return _CONFIRMATION_ERRORS.get(result.code, "I couldn't verify an order receipt. Please try again.")
    receipt = result.receipt
    status = "was already recorded" if result.replayed else "was recorded"
    return (
        f"Local demonstration order {receipt.order_id} {status}. "
        f"Order subtotal {_money(receipt.subtotal_cents)}."
    )
