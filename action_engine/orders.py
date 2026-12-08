"""SQLite persistence for committed local demonstration orders."""

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .cart import CartLine, CartSnapshot


@dataclass(frozen=True, slots=True)
class OrderReceipt:
    order_id: str
    cart_revision: int
    created_at_utc: str
    lines: tuple[CartLine, ...]
    subtotal_cents: int


class OrderRepository:
    def __init__(self, path: str | Path):
        if not str(path) or str(path) == ":memory:":
            raise ValueError("The order repository requires a database file")
        self._path = Path(path).resolve()
        with closing(sqlite3.connect(self._path)) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY NOT NULL,
                    session_owner TEXT NOT NULL,
                    cart_revision INTEGER NOT NULL CHECK (cart_revision > 0),
                    confirmation_digest TEXT NOT NULL UNIQUE,
                    created_at_utc TEXT NOT NULL,
                    lines_json TEXT NOT NULL,
                    subtotal_cents INTEGER NOT NULL CHECK (subtotal_cents > 0),
                    UNIQUE (session_owner, cart_revision)
                )
            """)

    def find_receipt(self, session_owner: str, digest: str) -> OrderReceipt | None:
        with closing(sqlite3.connect(self._path)) as connection:
            row = connection.execute(
                """
                SELECT order_id, cart_revision, created_at_utc, lines_json, subtotal_cents
                FROM orders
                WHERE session_owner = ? AND confirmation_digest = ?
                """,
                (session_owner, digest),
            ).fetchone()
        if row is None:
            return None
        order_id, revision, created_at, lines_json, subtotal = row
        try:
            lines = tuple(CartLine(**line) for line in json.loads(lines_json))
        except (TypeError, ValueError) as error:
            raise sqlite3.DataError("Invalid persisted order lines") from error
        return OrderReceipt(order_id, revision, created_at, lines, subtotal)

    def create_order(
        self, session_owner: str, digest: str, snapshot: CartSnapshot
    ) -> OrderReceipt:
        receipt = OrderReceipt(
            order_id=uuid4().hex,
            cart_revision=snapshot.revision,
            created_at_utc=datetime.now(UTC).isoformat(),
            lines=snapshot.lines,
            subtotal_cents=snapshot.subtotal_cents,
        )
        lines_json = json.dumps([asdict(line) for line in receipt.lines])
        with closing(sqlite3.connect(self._path)) as connection, connection:
            connection.execute(
                """
                INSERT INTO orders (
                    order_id, session_owner, cart_revision, confirmation_digest,
                    created_at_utc, lines_json, subtotal_cents
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt.order_id, session_owner, receipt.cart_revision, digest,
                    receipt.created_at_utc, lines_json, receipt.subtotal_cents,
                ),
            )
        return receipt
