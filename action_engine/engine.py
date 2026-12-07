"""Allowlisted tool dispatch for one untrusted proposal per request."""

import logging
from dataclasses import dataclass
from typing import Callable, Literal

from .cart import CartError, CartErrorCode, CartService, CartSnapshot
from .catalog import Catalog, MenuVariant

logger = logging.getLogger(__name__)

ToolData = tuple[MenuVariant, ...] | CartSnapshot
ToolCode = CartErrorCode | Literal[
    "ok", "no_proposal", "invalid_proposal", "unknown_tool", "invalid_arguments", "internal_error"
]


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    """Ownership supplied by the caller from its server-side session."""

    session_id: str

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


class ActionEngine:
    def __init__(self, catalog: Catalog):
        self._catalog = catalog
        self._carts = CartService(catalog)
        line_arguments = {"item_id": str, "size": str, "quantity": int}
        self._tools = {
            "get_menu": _Tool({}, self._get_menu),
            "add_to_cart": _Tool(line_arguments, self._carts.add_to_cart),
            "remove_from_cart": _Tool(line_arguments, self._carts.remove_from_cart),
            "get_cart": _Tool({}, self._carts.get_cart),
            "clear_cart": _Tool({}, self._carts.clear_cart),
        }

    def execute(self, proposal: object, context: ExecutionContext) -> ToolResult:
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
        if arguments.keys() != tool.arguments.keys() or any(
            type(arguments[name]) is not expected_type
            for name, expected_type in tool.arguments.items()
        ):
            return ToolResult("invalid_arguments", tool=tool_name)

        try:
            data = tool.handler(context.session_id, **arguments)
        except CartError as error:
            return ToolResult(error.code, tool=tool_name)
        except Exception:
            logger.exception("Registered tool %s failed", tool_name)
            return ToolResult("internal_error", tool=tool_name)
        return ToolResult("ok", tool=tool_name, data=data)

    def drop_session(self, context: ExecutionContext) -> None:
        self._carts.drop_session(context.session_id)

    def _get_menu(self, _session_id: str) -> tuple[MenuVariant, ...]:
        return self._catalog.variants
