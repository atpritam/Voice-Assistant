"""Model-free catalog, tool validation, and session cart tests."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from action_engine import ActionEngine, Catalog, CatalogError, ExecutionContext


class CatalogTests(unittest.TestCase):
    def load_text(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "menu.json"
            path.write_text(text, encoding="utf-8")
            return Catalog(path)

    def load_prices(self, prices, sizes=("Small", "Medium", "Large")):
        return self.load_text(json.dumps({
            "menu_highlights": {
                "sizes": list(sizes),
                "popular_pizzas": {"Test Pie": {"prices": prices}},
            }
        }))

    def test_repository_catalog_contains_all_priced_variants(self):
        expected = {
            "margherita": ("Margherita", (1500, 1700, 1900)),
            "pepperoni": ("Pepperoni", (1600, 1800, 2000)),
            "supreme": ("Supreme", (2200, 2400, 2600)),
            "hawaiian": ("Hawaiian", (1800, 2000, 2200)),
            "meat-lovers": ("Meat Lovers", (1800, 2000, 2200)),
            "veggie-deluxe": ("Veggie Deluxe", (2000, 2200, 2400)),
        }
        catalog = Catalog()
        self.assertEqual(len(catalog.variants), 18)
        for item_id, (display_name, prices) in expected.items():
            for size, price in zip(("small", "medium", "large"), prices):
                with self.subTest(item_id=item_id, size=size):
                    variant = catalog.get_variant(item_id, size)
                    self.assertEqual(variant.display_name, display_name)
                    self.assertEqual(variant.unit_price_cents, price)
                    self.assertIs(type(variant.unit_price_cents), int)
        self.assertIsNone(catalog.get_variant("coke", "small"))
        self.assertIsNone(catalog.get_variant("pepperoni", "family"))

    def test_decimal_prices_have_exact_integer_cents(self):
        catalog = self.load_prices({"Small": "$0.01", "Medium": "$20.29", "Large": "$105"})
        self.assertEqual([variant.unit_price_cents for variant in catalog.variants], [1, 2029, 10500])

    def test_only_explicitly_priced_sizes_are_available(self):
        catalog = self.load_prices({"Small": "$1.50"})
        self.assertEqual(len(catalog.variants), 1)
        self.assertIsNone(catalog.get_variant("test-pie", "medium"))

    def test_malformed_prices_are_rejected(self):
        for price in (15, 15.25, True, None, "15.25", "$-1", "$1.2", "$1.235", "$0", "$NaN"):
            with self.subTest(price=price), self.assertRaisesRegex(CatalogError, "[Pp]rice"):
                self.load_prices({"Small": price})

    def test_invalid_catalog_structure_is_rejected(self):
        invalid = (
            "{",
            "[]",
            "{}",
            '{"menu_highlights":{"sizes":"Small","popular_pizzas":{}}}',
            '{"menu_highlights":{"sizes":["Small"],"popular_pizzas":[]}}',
            '{"menu_highlights":{"sizes":["Small"],"popular_pizzas":{"Pizza":[]}}}',
            '{"menu_highlights":{"sizes":["Small"],"popular_pizzas":{"Pizza":{"prices":{}}}}}',
        )
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(CatalogError):
                self.load_text(text)

    def test_nonstandard_json_constants_are_rejected(self):
        text = (
            '{"menu_highlights":{"sizes":["Small"],"popular_pizzas":'
            '{"Pizza":{"prices":{"Small":"$15"},"description":NaN}}}}'
        )
        with self.assertRaisesRegex(CatalogError, "Invalid JSON constant"):
            self.load_text(text)

    def test_missing_catalog_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(CatalogError):
            Catalog(Path(directory) / "missing.json")

    def test_undeclared_sizes_are_rejected(self):
        with self.assertRaisesRegex(CatalogError, "Undeclared size"):
            self.load_prices({"Family": "$25"})

    def test_duplicate_json_keys_are_rejected(self):
        text = (
            '{"menu_highlights":{"sizes":["Small"],"popular_pizzas":'
            '{"Pizza":{"prices":{"Small":"$15","Small":"$17"}}}}}'
        )
        with self.assertRaisesRegex(CatalogError, "Duplicate catalog key"):
            self.load_text(text)

    def test_duplicate_canonical_sizes_are_rejected(self):
        with self.assertRaisesRegex(CatalogError, "Duplicate canonical pizza size"):
            self.load_prices({"Small": "$15"}, sizes=("Small", "small"))

    def test_duplicate_canonical_items_are_rejected(self):
        text = (
            '{"menu_highlights":{"sizes":["Small"],"popular_pizzas":'
            '{"Test Pie":{"prices":{"Small":"$15"}},"Test-Pie":{"prices":{"Small":"$17"}}}}}'
        )
        with self.assertRaisesRegex(CatalogError, "Duplicate canonical pizza item"):
            self.load_text(text)

    def test_duplicate_canonical_variants_are_rejected(self):
        with self.assertRaisesRegex(CatalogError, "Duplicate pizza variant"):
            self.load_prices({"Small": "$15", "small": "$17"})


class ActionEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = ActionEngine(Catalog())
        self.alice = ExecutionContext("socket-alice")
        self.bob = ExecutionContext("socket-bob")

    def call(self, tool, context=None, **arguments):
        return self.engine.execute({"tool": tool, "arguments": arguments}, context or self.alice)

    def add(self, quantity=1, item_id="pepperoni", size="large", context=None):
        return self.call("add_to_cart", context, item_id=item_id, size=size, quantity=quantity)

    def remove(self, quantity=1, item_id="pepperoni", size="large", context=None):
        return self.call("remove_from_cart", context, item_id=item_id, size=size, quantity=quantity)

    def cart(self, context=None):
        result = self.call("get_cart", context)
        self.assertTrue(result.ok)
        return result.data

    def assert_rejected(self, result, code, previous):
        self.assertEqual(result.code, code)
        self.assertFalse(result.ok)
        self.assertIsNone(result.data)
        self.assertEqual(self.cart(), previous)

    def test_no_proposal_is_a_no_op(self):
        before = self.cart()
        result = self.engine.execute(None, self.alice)
        self.assertTrue(result.ok)
        self.assertEqual(result.code, "no_proposal")
        self.assertIsNone(result.data)
        self.assertEqual(self.cart(), before)

    def test_get_menu_is_read_only(self):
        result = self.call("get_menu")
        self.assertTrue(result.ok)
        self.assertEqual(result.code, "ok")
        self.assertEqual(result.tool, "get_menu")
        self.assertEqual(len(result.data), 18)
        self.assertEqual(self.cart().revision, 0)

    def test_add_merges_variants_and_computes_totals(self):
        first = self.add(2).data
        self.assertEqual((first.revision, first.total_units, first.subtotal_cents), (1, 2, 4000))
        self.assertEqual(self.add().data.lines[0].quantity, 3)
        cart = self.add(2, size="small").data
        self.assertEqual(cart.revision, 3)
        self.assertEqual(cart.total_units, 5)
        self.assertEqual(cart.subtotal_cents, 9200)
        self.assertEqual(
            [(line.size, line.quantity, line.unit_price_cents, line.subtotal_cents) for line in cart.lines],
            [("large", 3, 2000, 6000), ("small", 2, 1600, 3200)],
        )

    def test_remove_decrements_and_deletes_empty_line(self):
        self.add(2)
        reduced = self.remove().data
        self.assertEqual((reduced.revision, reduced.total_units, reduced.subtotal_cents), (2, 1, 2000))
        empty = self.remove().data
        self.assertEqual((empty.revision, empty.lines, empty.subtotal_cents), (3, (), 0))

    def test_remove_rejects_missing_and_excessive_quantities(self):
        self.assert_rejected(self.remove(), "item_not_in_cart", self.cart())
        before = self.add(2).data
        self.assert_rejected(self.remove(size="small"), "item_not_in_cart", before)
        self.assert_rejected(self.remove(3), "insufficient_quantity", before)

    def test_clear_only_increments_revision_when_cart_changes(self):
        self.assertEqual(self.call("clear_cart").data.revision, 0)
        self.add(2)
        cleared = self.call("clear_cart").data
        self.assertEqual((cleared.revision, cleared.lines, cleared.total_units), (2, (), 0))
        self.assertEqual(self.call("clear_cart").data, cleared)
        self.assertEqual(self.add().data.revision, 3)

    def test_invalid_items_and_sizes_are_rejected(self):
        before = self.add().data
        for item_id, size in (("coke", "small"), ("pepperoni", "family"), ("Pepperoni", "large"), ("", "")):
            with self.subTest(item_id=item_id, size=size):
                self.assert_rejected(self.add(item_id=item_id, size=size), "unknown_variant", before)
                self.assert_rejected(self.remove(item_id=item_id, size=size), "unknown_variant", before)

    def test_invalid_quantity_types_are_rejected(self):
        before = self.add().data
        for quantity in (True, False, 1.0, "1", None, []):
            with self.subTest(quantity=quantity):
                self.assert_rejected(self.add(quantity), "invalid_arguments", before)
                self.assert_rejected(self.remove(quantity), "invalid_arguments", before)

    def test_invalid_quantity_values_are_rejected(self):
        before = self.add().data
        for quantity in (0, -1, 11, 10**20):
            with self.subTest(quantity=quantity):
                self.assert_rejected(self.add(quantity), "invalid_quantity", before)
                self.assert_rejected(self.remove(quantity), "invalid_quantity", before)

    def test_per_variant_limit_rejects_overflow(self):
        before = self.add(10).data
        self.assertEqual(before.total_units, 10)
        self.assert_rejected(self.add(), "variant_limit_exceeded", before)
        self.assertTrue(self.add(size="medium").ok)

    def test_total_limit_rejects_overflow(self):
        for size in ("small", "medium", "large"):
            self.assertTrue(self.add(10, size=size).ok)
        before = self.cart()
        self.assertEqual(before.total_units, 30)
        self.assert_rejected(self.add(1, item_id="margherita"), "cart_limit_exceeded", before)
        self.assertTrue(self.remove().ok)
        self.assertEqual(self.add(1, item_id="margherita").data.total_units, 30)

    def test_unknown_tools_are_rejected(self):
        before = self.add().data
        for tool in ("drop_session", "confirm_order", "__getattribute__", "unknown"):
            with self.subTest(tool=tool):
                self.assert_rejected(self.call(tool), "unknown_tool", before)

    def test_malformed_proposals_are_rejected(self):
        before = self.add().data
        valid = {"tool": "clear_cart", "arguments": {}}
        malformed = (
            "clear_cart", 17, [], [valid], [valid, valid], {},
            {"tool": "clear_cart"},
            {"tool": "clear_cart", "arguments": None},
            {"tool": [], "arguments": {}},
            {"tool": "", "arguments": {}},
            {**valid, "another_tool": valid},
        )
        for proposal in malformed:
            with self.subTest(proposal=proposal):
                self.assert_rejected(
                    self.engine.execute(proposal, self.alice), "invalid_proposal", before
                )

    def test_required_and_permitted_arguments(self):
        before = self.add().data
        valid = {"item_id": "pepperoni", "size": "large", "quantity": 1}
        for missing in valid:
            args = {name: value for name, value in valid.items() if name != missing}
            with self.subTest(missing=missing):
                self.assert_rejected(self.call("add_to_cart", **args), "invalid_arguments", before)
        for key, value in (("item_id", 1), ("size", ["large"]), ("toppings", ["basil"])):
            with self.subTest(key=key):
                args = {**valid, key: value}
                self.assert_rejected(self.call("add_to_cart", **args), "invalid_arguments", before)
        for tool in ("get_cart", "get_menu", "clear_cart"):
            with self.subTest(tool=tool):
                self.assert_rejected(self.call(tool, extra=True), "invalid_arguments", before)

    def test_price_and_session_identity_injection_are_rejected(self):
        before = self.add().data
        other = self.add(2, context=self.bob).data
        valid = {"item_id": "pepperoni", "size": "large", "quantity": 1}
        for injected in (
            {"price": 1}, {"unit_price_cents": 1}, {"total_cents": 1},
            {"session_id": self.bob.session_id}, {"authorized": True},
        ):
            with self.subTest(injected=injected):
                self.assert_rejected(
                    self.call("add_to_cart", **valid, **injected), "invalid_arguments", before
                )
        proposal = {"tool": "clear_cart", "arguments": {}, "session_id": self.bob.session_id}
        self.assert_rejected(self.engine.execute(proposal, self.alice), "invalid_proposal", before)
        self.assertEqual(self.cart(self.bob), other)

    def test_two_sessions_have_independent_carts_and_revisions(self):
        self.add(2)
        self.assertEqual(self.cart(self.bob).revision, 0)
        self.assertFalse(self.remove(context=self.bob).ok)
        other = self.add(3, context=self.bob).data
        self.assertEqual(other.total_units, 3)
        self.assertEqual(self.cart().total_units, 2)
        self.call("clear_cart")
        self.assertEqual(self.cart(self.bob), other)

    def test_snapshots_remain_immutable_across_later_requests(self):
        snapshot = self.add(2).data
        with self.assertRaises(FrozenInstanceError):
            snapshot.revision = 100
        with self.assertRaises(FrozenInstanceError):
            snapshot.lines[0].quantity = 100
        self.add()
        self.assertEqual((snapshot.revision, snapshot.lines[0].quantity), (1, 2))
        self.assertEqual(self.cart().lines[0].quantity, 3)

    def test_disconnect_cleanup_is_idempotent_and_session_specific(self):
        self.add(2)
        other = self.add(3, context=self.bob).data
        self.engine.drop_session(self.alice)
        self.engine.drop_session(self.alice)
        self.assertEqual((self.cart().revision, self.cart().lines), (0, ()))
        self.assertEqual(self.cart(self.bob), other)

    def test_concurrent_adds_cannot_exceed_variant_limit_or_lose_updates(self):
        barrier = Barrier(16)

        def add():
            barrier.wait(timeout=5)
            return self.add()

        with ThreadPoolExecutor(max_workers=16) as workers:
            futures = [workers.submit(add) for _ in range(16)]
            results = [future.result() for future in futures]
        self.assertEqual(sorted(result.data.revision for result in results if result.ok), list(range(1, 11)))
        self.assertEqual([result.code for result in results if not result.ok], ["variant_limit_exceeded"] * 6)
        self.assertEqual((self.cart().total_units, self.cart().revision), (10, 10))

    def test_concurrent_adds_and_removals_are_atomic(self):
        self.add(5)
        barrier = Barrier(10)

        def change(operation):
            barrier.wait(timeout=5)
            return operation()

        with ThreadPoolExecutor(max_workers=10) as workers:
            futures = [workers.submit(change, operation) for operation in [self.add, self.remove] * 5]
            results = [future.result() for future in futures]
        self.assertTrue(all(result.ok for result in results))
        self.assertEqual((self.cart().total_units, self.cart().revision), (5, 11))

    def test_unexpected_handler_error_returns_separate_code(self):
        before = self.add().data
        with patch.object(Catalog, "get_variant", side_effect=RuntimeError("unexpected failure")):
            with self.assertLogs("action_engine.engine", level="ERROR"):
                result = self.add()
        self.assert_rejected(result, "internal_error", before)


if __name__ == "__main__":
    unittest.main()
