"""Load priced pizza variants from the restaurant configuration."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parents[1] / "utils" / "res_info.json"
NAME_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[ -][A-Za-z0-9]+)*")
PRICE_PATTERN = re.compile(r"\$(0|[1-9][0-9]*)(?:\.([0-9]{2}))?")


class CatalogError(ValueError):
    """The restaurant configuration could not be loaded as a priced catalog."""


@dataclass(frozen=True, slots=True)
class MenuVariant:
    item_id: str
    display_name: str
    size: str
    unit_price_cents: int


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise CatalogError(f"Duplicate catalog key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> NoReturn:
    raise CatalogError(f"Invalid JSON constant: {value}")


def _identifier(name: object) -> str:
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        raise CatalogError(f"Invalid pizza name or size: {name!r}")
    return name.lower().replace(" ", "-")


def _price_cents(price: object) -> int:
    match = PRICE_PATTERN.fullmatch(price) if isinstance(price, str) else None
    if match is None:
        raise CatalogError(f"Invalid catalog price: {price!r}")
    dollars, cents = match.groups()
    try:
        amount = int(dollars) * 100 + int(cents or "0")
    except ValueError as error:
        raise CatalogError("Invalid catalog price") from error
    if amount <= 0:
        raise CatalogError("Catalog prices must be positive")
    return amount


class Catalog:
    def __init__(self, path: str | Path = DEFAULT_CATALOG_PATH):
        try:
            with Path(path).open(encoding="utf-8") as source:
                data = json.load(
                    source,
                    object_pairs_hook=_unique_object,
                    parse_constant=_reject_json_constant,
                )
        except CatalogError:
            raise
        except (OSError, ValueError, RecursionError) as error:
            raise CatalogError(f"Could not read catalog: {path}") from error

        menu = data.get("menu_highlights") if isinstance(data, dict) else None
        if not isinstance(menu, dict):
            raise CatalogError("Missing or invalid menu_highlights")
        sizes = menu.get("sizes")
        pizzas = menu.get("popular_pizzas")
        if not isinstance(sizes, list) or not sizes:
            raise CatalogError("Expected a nonempty list of pizza sizes")
        if not isinstance(pizzas, dict) or not pizzas:
            raise CatalogError("Expected a nonempty object of priced pizzas")

        size_ids = {_identifier(name) for name in sizes}
        if len(size_ids) != len(sizes):
            raise CatalogError("Duplicate canonical pizza size")

        variants: dict[tuple[str, str], MenuVariant] = {}
        item_ids: set[str] = set()
        for name, pizza in pizzas.items():
            item_id = _identifier(name)
            if item_id in item_ids:
                raise CatalogError(f"Duplicate canonical pizza item: {item_id!r}")
            item_ids.add(item_id)
            prices = pizza.get("prices") if isinstance(pizza, dict) else None
            if not isinstance(prices, dict) or not prices:
                raise CatalogError(f"Missing or invalid prices for {name!r}")
            for size_name, price in prices.items():
                size = _identifier(size_name)
                if size not in size_ids:
                    raise CatalogError(f"Undeclared size {size_name!r} for {name!r}")
                key = (item_id, size)
                if key in variants:
                    raise CatalogError(f"Duplicate pizza variant: {key!r}")
                variants[key] = MenuVariant(item_id, name, size, _price_cents(price))

        self._variants = variants
        self._menu = tuple(variants.values())

    @property
    def variants(self) -> tuple[MenuVariant, ...]:
        return self._menu

    def get_variant(self, item_id: str, size: str) -> MenuVariant | None:
        return self._variants.get((item_id, size))
