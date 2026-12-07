"""Framework-independent restaurant catalog, carts, and tools."""

from .cart import CartLine, CartService, CartSnapshot
from .catalog import Catalog, CatalogError, MenuVariant
from .engine import ActionEngine, ExecutionContext, ToolResult

__all__ = [
    "ActionEngine",
    "CartLine",
    "CartService",
    "CartSnapshot",
    "Catalog",
    "CatalogError",
    "ExecutionContext",
    "MenuVariant",
    "ToolResult",
]
