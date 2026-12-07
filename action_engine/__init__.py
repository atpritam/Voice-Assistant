"""Framework-independent restaurant catalog, carts, and tools."""

from .cart import CartLine, CartService, CartSnapshot
from .catalog import Catalog, CatalogError, MenuVariant
from .checkout import CheckoutReview, ConfirmationChallenge, ConfirmationResult
from .engine import ActionEngine, ExecutionContext, ToolResult
from .orders import OrderReceipt, OrderRepository

__all__ = [
    "ActionEngine",
    "CartLine",
    "CartService",
    "CartSnapshot",
    "Catalog",
    "CatalogError",
    "CheckoutReview",
    "ConfirmationChallenge",
    "ConfirmationResult",
    "ExecutionContext",
    "MenuVariant",
    "OrderReceipt",
    "OrderRepository",
    "ToolResult",
]
