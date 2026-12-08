"""Model-free checkout, SQLite, and session lifecycle tests."""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch

from action_engine import ActionEngine, CartSnapshot, Catalog, ExecutionContext, OrderRepository


class OrderConfirmationTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "orders.sqlite3"
        self.orders = OrderRepository(self.path)
        self.now = 2_000.0
        self.engine = ActionEngine(Catalog(), self.orders, clock=lambda: self.now)
        self.alice = ExecutionContext("socket-alice")
        self.bob = ExecutionContext("socket-bob")

    def call(self, tool, context=None, **arguments):
        return self.engine.execute({"tool": tool, "arguments": arguments}, context or self.alice)

    def add(self, quantity=1, size="large", context=None):
        return self.call("add_to_cart", context, item_id="pepperoni", size=size, quantity=quantity)

    def review(self, context=None):
        context = context or self.alice
        result = self.call("get_cart", context, review_for_checkout=True)
        self.assertTrue(result.ok)
        challenge = self.engine.get_confirmation_challenge(context, result.data.review_id)
        self.assertIsNotNone(challenge)
        return result.data, challenge

    def confirm(self, token=None, context=None, *, explicit=True):
        return self.engine.confirm_order(context or self.alice, token, explicitly_confirmed=explicit)

    def rows(self):
        with closing(sqlite3.connect(self.path)) as connection:
            connection.row_factory = sqlite3.Row
            return connection.execute("SELECT * FROM orders").fetchall()

    def test_review_returns_snapshot_and_separate_sensitive_challenge(self):
        self.add(2)
        self.add(1, size="small")
        result = self.call("get_cart", review_for_checkout=True)
        self.assertTrue(result.ok)
        review = result.data
        challenge = self.engine.get_confirmation_challenge(self.alice, review.review_id)
        self.assertEqual((review.cart.revision, review.cart.subtotal_cents), (2, 5600))
        self.assertEqual(challenge.review_id, review.review_id)
        self.assertEqual(len(challenge.token), 43)
        self.assertNotIn(challenge.token, repr(result))
        self.assertNotIn(challenge.token, repr(challenge))
        self.assertNotIn(challenge.token, repr(self.alice))
        self.assertNotIn(challenge.token, json.dumps(asdict(result)))
        self.assertEqual(self.rows(), [])

    def test_plain_or_false_get_cart_does_not_replace_pending_review(self):
        self.add()
        review, challenge = self.review()
        for arguments in ({}, {"review_for_checkout": False}):
            with self.subTest(arguments=arguments):
                result = self.call("get_cart", **arguments)
                self.assertIsInstance(result.data, CartSnapshot)
                self.assertEqual(result.data, review.cart)
        self.assertEqual(self.engine.get_confirmation_challenge(self.alice, review.review_id), challenge)

    def test_review_rejects_empty_cart_and_nonboolean_flag(self):
        self.assertEqual(self.call("get_cart", review_for_checkout=True).code, "empty_cart")
        for value in (1, "true", None, []):
            with self.subTest(value=value):
                result = self.call("get_cart", review_for_checkout=value)
                self.assertEqual(result.code, "invalid_arguments")

    def test_valid_confirmation_persists_reviewed_lines_and_clears_cart(self):
        self.add(2)
        self.add(1, size="small")
        review, challenge = self.review()
        result = self.confirm(challenge.token)
        self.assertTrue(result.ok)
        self.assertFalse(result.replayed)
        receipt = result.receipt
        self.assertEqual(receipt.cart_revision, review.cart.revision)
        self.assertEqual(receipt.lines, review.cart.lines)
        self.assertEqual(receipt.subtotal_cents, 5600)
        self.assertEqual(datetime.fromisoformat(receipt.created_at_utc).tzinfo, UTC)
        row, = self.rows()
        self.assertEqual(row["order_id"], receipt.order_id)
        self.assertEqual(row["cart_revision"], receipt.cart_revision)
        self.assertEqual(json.loads(row["lines_json"]), [asdict(line) for line in receipt.lines])
        self.assertEqual(row["subtotal_cents"], 5600)
        cart = self.call("get_cart").data
        self.assertEqual((cart.revision, cart.lines), (3, ()))
        self.assertIsNone(self.engine.get_confirmation_challenge(self.alice, review.review_id))

    def test_token_does_not_replace_explicit_authorization(self):
        self.add()
        review, challenge = self.review()
        for explicit in (False, "true", 1):
            with self.subTest(explicit=explicit):
                self.assertEqual(self.confirm(challenge.token, explicit=explicit).code, "confirmation_required")
        self.assertEqual(self.call("get_cart").data, review.cart)
        self.assertEqual(self.rows(), [])

    def test_missing_malformed_and_incorrect_tokens_fail(self):
        self.add()
        review, challenge = self.review()
        incorrect = ("A" if challenge.token[0] != "A" else "B") + challenge.token[1:]
        for invalid in (None, "", "short", "!" * 43, "$" + challenge.token, 123, incorrect):
            with self.subTest(invalid_type=type(invalid).__name__):
                self.assertEqual(self.confirm(invalid).code, "invalid_token")
        self.assertEqual(self.call("get_cart").data, review.cart)
        self.assertEqual(self.rows(), [])
        self.assertTrue(self.confirm(challenge.token).ok)

    def test_expiration_is_enforced_at_exactly_five_minutes(self):
        self.add()
        review, challenge = self.review()
        self.now += 299
        self.assertIsNotNone(self.engine.get_confirmation_challenge(self.alice, review.review_id))
        self.now += 1
        self.assertIsNone(self.engine.get_confirmation_challenge(self.alice, review.review_id))
        self.assertEqual(self.confirm(challenge.token).code, "confirmation_expired")
        self.assertEqual(self.rows(), [])
        self.assertEqual(self.call("get_cart").data, review.cart)

    def test_every_cart_change_invalidates_the_review(self):
        mutations = (
            ("add_to_cart", {"item_id": "pepperoni", "size": "large", "quantity": 1}),
            ("remove_from_cart", {"item_id": "pepperoni", "size": "large", "quantity": 1}),
            ("clear_cart", {}),
        )
        for tool, arguments in mutations:
            with self.subTest(tool=tool):
                self.add(2)
                review, challenge = self.review()
                self.assertEqual(self.call(tool, **arguments).data.revision, review.cart.revision + 1)
                self.assertIsNone(self.engine.get_confirmation_challenge(self.alice, review.review_id))
                self.assertEqual(self.confirm(challenge.token).code, "invalid_token")
        self.assertEqual(self.rows(), [])

    def test_rejected_mutations_preserve_a_review(self):
        self.add(2)
        review, challenge = self.review()
        result = self.call("remove_from_cart", item_id="pepperoni", size="large", quantity=3)
        self.assertEqual(result.code, "insufficient_quantity")
        self.assertEqual(self.add(10).code, "variant_limit_exceeded")
        self.assertEqual(self.add(True).code, "invalid_arguments")
        self.assertEqual(self.call("get_cart").data, review.cart)
        self.assertTrue(self.confirm(challenge.token).ok)

    def test_replacing_a_review_invalidates_the_previous_token(self):
        self.add()
        previous, first = self.review()
        current, second = self.review()
        self.assertEqual(previous.cart, current.cart)
        self.assertNotEqual(previous.review_id, current.review_id)
        self.assertNotEqual(first.token, second.token)
        self.assertIsNone(self.engine.get_confirmation_challenge(self.alice, previous.review_id))
        self.assertEqual(self.confirm(first.token).code, "invalid_token")
        self.assertTrue(self.confirm(second.token).ok)

    def test_cancelled_pending_review_cannot_be_confirmed(self):
        self.add()
        review, challenge = self.review()
        self.assertTrue(self.engine.cancel_checkout(self.alice))
        self.assertFalse(self.engine.cancel_checkout(self.alice))
        self.assertIsNone(self.engine.get_confirmation_challenge(self.alice, review.review_id))
        self.assertEqual(self.confirm(challenge.token).code, "invalid_token")
        self.assertEqual(self.call("get_cart").data, review.cart)
        self.assertEqual(self.rows(), [])

    def test_cross_session_review_and_confirmation_are_rejected(self):
        self.add()
        review, challenge = self.review()
        self.add(context=self.bob)
        self.review(self.bob)
        same_label = ExecutionContext(self.alice.session_id)
        self.add(context=same_label)
        for context in (self.bob, same_label):
            with self.subTest(context=context):
                self.assertIsNone(self.engine.get_confirmation_challenge(context, review.review_id))
                self.assertEqual(self.confirm(challenge.token, context).code, "invalid_token")
        self.assertTrue(self.confirm(challenge.token).ok)
        self.assertEqual(self.confirm(challenge.token, self.bob).code, "invalid_token")

    def test_disconnect_blocks_late_requests_and_reuse_of_the_socket_label(self):
        self.add()
        review, challenge = self.review()
        self.engine.drop_session(self.alice)
        self.assertEqual(self.call("get_cart").data.lines, ())
        self.assertEqual(self.add().code, "session_closed")
        self.assertEqual(self.call("get_cart", review_for_checkout=True).code, "session_closed")
        self.assertIsNone(self.engine.get_confirmation_challenge(self.alice, review.review_id))
        self.assertEqual(self.confirm(challenge.token).code, "session_closed")
        replacement = ExecutionContext(self.alice.session_id)
        self.assertEqual(self.add(context=replacement).data.revision, 1)
        new_review, new_challenge = self.review(replacement)
        self.assertEqual(review.cart, new_review.cart)
        self.assertEqual(self.confirm(challenge.token, replacement).code, "invalid_token")
        self.assertTrue(self.confirm(new_challenge.token, replacement).ok)

    def test_dropping_an_unused_context_also_blocks_late_work(self):
        self.engine.drop_session(self.alice)
        self.assertEqual(self.add().code, "session_closed")
        self.assertEqual(self.call("get_cart", review_for_checkout=True).code, "session_closed")

    def test_reconnected_socket_can_order_at_same_revision_without_inheriting_receipt(self):
        self.add()
        _, first = self.review()
        self.assertTrue(self.confirm(first.token).ok)
        self.engine.drop_session(self.alice)
        replacement = ExecutionContext(self.alice.session_id)
        self.add(context=replacement)
        _, second = self.review(replacement)
        self.assertEqual(self.confirm(first.token, replacement).code, "invalid_token")
        self.assertTrue(self.confirm(second.token, replacement).ok)
        rows = self.rows()
        self.assertEqual([row["cart_revision"] for row in rows], [1, 1])
        self.assertEqual(len({row["session_owner"] for row in rows}), 2)

    def test_generic_executor_cannot_confirm_orders(self):
        self.add()
        review, challenge = self.review()
        self.assertEqual(self.call("confirm_order", token=challenge.token).code, "unknown_tool")
        self.assertEqual(self.call("get_cart").data, review.cart)
        self.assertEqual(self.rows(), [])

    def test_duplicate_and_concurrent_confirmations_create_one_order(self):
        self.add()
        _, challenge = self.review()
        barrier = Barrier(8)

        def confirm_together():
            barrier.wait(timeout=5)
            return self.confirm(challenge.token)

        with ThreadPoolExecutor(max_workers=8) as workers:
            futures = [workers.submit(confirm_together) for _ in range(8)]
            results = [future.result() for future in futures]

        self.assertTrue(all(result.ok for result in results))
        self.assertEqual(sum(not result.replayed for result in results), 1)
        self.assertEqual(len({result.receipt.order_id for result in results}), 1)
        repeated = self.confirm(challenge.token)
        self.assertTrue(repeated.replayed)
        self.assertEqual(repeated.receipt, results[0].receipt)
        self.assertEqual(len(self.rows()), 1)

    def test_mutation_during_commit_runs_after_reviewed_cart_is_cleared(self):
        self.add(2)
        review, challenge = self.review()
        committing = Event()
        release_commit = Event()
        mutation_started = Event()
        create_order = self.orders.create_order

        def pause_commit(*args):
            committing.set()
            if not release_commit.wait(timeout=5):
                raise AssertionError("Commit was not released")
            return create_order(*args)

        def mutate():
            mutation_started.set()
            return self.add(size="small")

        with patch.object(self.orders, "create_order", side_effect=pause_commit):
            with ThreadPoolExecutor(max_workers=2) as workers:
                confirmation = workers.submit(self.confirm, challenge.token)
                try:
                    self.assertTrue(committing.wait(timeout=5))
                    mutation = workers.submit(mutate)
                    self.assertTrue(mutation_started.wait(timeout=5))
                    self.assertFalse(mutation.done())
                finally:
                    release_commit.set()
                self.assertEqual(confirmation.result().receipt.lines, review.cart.lines)
                updated = mutation.result().data
        self.assertEqual([(line.size, line.quantity) for line in updated.lines], [("small", 1)])
        self.assertEqual(updated.revision, review.cart.revision + 2)

    def test_disconnect_during_commit_serializes_and_blocks_replay(self):
        self.add()
        _, challenge = self.review()
        committing = Event()
        release_commit = Event()
        disconnect_started = Event()
        create_order = self.orders.create_order

        def pause_commit(*args):
            committing.set()
            if not release_commit.wait(timeout=5):
                raise AssertionError("Commit was not released")
            return create_order(*args)

        def disconnect():
            disconnect_started.set()
            self.engine.drop_session(self.alice)

        with patch.object(self.orders, "create_order", side_effect=pause_commit):
            with ThreadPoolExecutor(max_workers=2) as workers:
                confirmation = workers.submit(self.confirm, challenge.token)
                try:
                    self.assertTrue(committing.wait(timeout=5))
                    cleanup = workers.submit(disconnect)
                    self.assertTrue(disconnect_started.wait(timeout=5))
                    self.assertFalse(cleanup.done())
                finally:
                    release_commit.set()
                self.assertTrue(confirmation.result().ok)
                cleanup.result()
        self.assertEqual(self.confirm(challenge.token).code, "session_closed")
        self.assertEqual(self.add().code, "session_closed")
        self.assertEqual(len(self.rows()), 1)

    def test_committed_replay_survives_expiry_and_cancel_without_touching_new_cart(self):
        self.add()
        _, first = self.review()
        committed = self.confirm(first.token)
        self.now += 301
        self.add(2, size="small")
        newer, _ = self.review()
        self.assertTrue(self.engine.cancel_checkout(self.alice))
        current, current_challenge = self.review()
        replay = self.confirm(first.token)
        self.assertTrue(replay.replayed)
        self.assertEqual(replay.receipt, committed.receipt)
        self.assertEqual(self.call("get_cart").data, newer.cart)
        self.assertEqual(
            self.engine.get_confirmation_challenge(self.alice, current.review_id), current_challenge
        )
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.confirm(first.token, explicit=False).code, "confirmation_required")
        self.engine.drop_session(self.alice)
        self.assertEqual(self.confirm(first.token).code, "session_closed")

    def test_database_reopening_and_digest_only_storage(self):
        self.add()
        _, challenge = self.review()
        committed = self.confirm(challenge.token)
        row, = self.rows()
        digest = hashlib.sha256(challenge.token.encode("ascii")).hexdigest()
        self.assertEqual(row["confirmation_digest"], digest)
        self.assertNotEqual(row["session_owner"], self.alice.session_id)
        self.assertNotIn(challenge.token.encode("ascii"), self.path.read_bytes())
        reopened = OrderRepository(self.path)
        self.assertEqual(reopened.find_receipt(row["session_owner"], digest), committed.receipt)
        self.assertIsNone(reopened.find_receipt("another-owner", digest))

        snapshot = self.add(context=self.bob).data
        with self.assertRaises(sqlite3.IntegrityError):
            reopened.create_order("another-owner", digest, snapshot)
        with self.assertRaises(sqlite3.IntegrityError):
            reopened.create_order(row["session_owner"], "different-digest", snapshot)
        self.assertEqual(len(self.rows()), 1)

    def test_sqlite_failure_preserves_cart_and_allows_safe_retry(self):
        self.add()
        review, challenge = self.review()
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("""
                CREATE TRIGGER reject_insert BEFORE INSERT ON orders
                BEGIN SELECT RAISE(ABORT, 'test failure'); END
            """)
        failure = self.confirm(challenge.token)
        self.assertEqual(failure.code, "persistence_error")
        self.assertIsNone(failure.receipt)
        self.assertEqual(self.call("get_cart").data, review.cart)
        self.assertEqual(self.rows(), [])
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("DROP TRIGGER reject_insert")
        self.assertTrue(self.confirm(challenge.token).ok)
        self.assertTrue(self.confirm(challenge.token).replayed)
        self.assertEqual(len(self.rows()), 1)

    def test_uncertain_commit_is_verified_before_success(self):
        self.add()
        _, challenge = self.review()
        create_order = self.orders.create_order

        def commit_and_lose_response(*args):
            create_order(*args)
            raise sqlite3.OperationalError("lost commit response")

        with patch.object(self.orders, "create_order", side_effect=commit_and_lose_response):
            result = self.confirm(challenge.token)
        self.assertTrue(result.ok)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.call("get_cart").data.lines, ())
        self.assertEqual(self.confirm(challenge.token).receipt, result.receipt)

    def test_unverified_commit_leaves_cart_and_retry_reads_before_inserting(self):
        self.add()
        review, challenge = self.review()
        create_order = self.orders.create_order

        def commit_and_lose_response(*args):
            create_order(*args)
            raise sqlite3.OperationalError("lost commit response")

        with patch.object(self.orders, "create_order", side_effect=commit_and_lose_response):
            with patch.object(self.orders, "find_receipt", side_effect=[None, sqlite3.OperationalError()]):
                self.assertEqual(self.confirm(challenge.token).code, "persistence_error")
        self.assertEqual(self.call("get_cart").data, review.cart)
        self.now += 301
        with patch.object(self.orders, "create_order") as insert:
            recovered = self.confirm(challenge.token)
            insert.assert_not_called()
        self.assertTrue(recovered.replayed)
        self.assertEqual(self.call("get_cart").data.lines, ())
        self.assertEqual(len(self.rows()), 1)


if __name__ == "__main__":
    unittest.main()
