"""
db.py
-----
This module stands in for the client's real data warehouse. In the actual
project this would be Redshift / Snowflake / whatever Compass ran on. Here
we use an in-memory SQLite database so the whole pipeline is runnable
end-to-end without any external infrastructure.

Schema (deliberately simple, but mirrors the shape a real vending-machine
analytics table would have):

    sales(
        sale_id, sale_date, market_area, lob, product_category,
        item_name, units_sold, revenue
    )

    service_events(
        event_id, machine_id, market_area, lob, service_date
    )
"""

import sqlite3
from datetime import date, timedelta
import random

DB_PATH = ":memory:"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


_MARKETS = ["Northeast", "Midwest", "West Coast", "Southeast"]
_LOBS = ["Snacks & Beverages", "Fresh Food", "Office Coffee Service"]
_CATEGORIES = {
    "Snacks & Beverages": ["Chips", "Candy", "Soda", "Water"],
    "Fresh Food": ["Sandwiches", "Salads", "Fruit Cups"],
    "Office Coffee Service": ["Ground Coffee", "Coffee Pods", "Creamer"],
}
_ITEMS = {
    "Chips": ["Salted Chips", "BBQ Chips", "Pretzels"],
    "Candy": ["Chocolate Bar", "Gummy Bears"],
    "Soda": ["Cola", "Lemon Soda"],
    "Water": ["Still Water", "Sparkling Water"],
    "Sandwiches": ["Turkey Sandwich", "Veggie Wrap"],
    "Salads": ["Caesar Salad", "Garden Salad"],
    "Fruit Cups": ["Mixed Fruit Cup"],
    "Ground Coffee": ["Dark Roast", "Medium Roast"],
    "Coffee Pods": ["Espresso Pods"],
    "Creamer": ["Liquid Creamer"],
}


def _seed(conn):
    cur = conn.cursor()
    cur.execute(
        """CREATE TABLE sales (
            sale_id INTEGER PRIMARY KEY,
            sale_date TEXT,
            market_area TEXT,
            lob TEXT,
            product_category TEXT,
            item_name TEXT,
            units_sold INTEGER,
            revenue REAL
        )"""
    )
    cur.execute(
        """CREATE TABLE service_events (
            event_id INTEGER PRIMARY KEY,
            machine_id TEXT,
            market_area TEXT,
            lob TEXT,
            service_date TEXT
        )"""
    )

    rng = random.Random(42)
    today = date.today()
    sale_id = 1
    for days_ago in range(0, 120):  # ~4 months of history
        d = today - timedelta(days=days_ago)
        for market in _MARKETS:
            for lob in _LOBS:
                for category in _CATEGORIES[lob]:
                    for item in _ITEMS[category]:
                        if rng.random() < 0.6:  # not every item sells every day
                            units = rng.randint(1, 40)
                            price = round(rng.uniform(1.5, 9.0), 2)
                            cur.execute(
                                """INSERT INTO sales
                                   (sale_date, market_area, lob, product_category,
                                    item_name, units_sold, revenue)
                                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                                (d.isoformat(), market, lob, category, item,
                                 units, round(units * price, 2)),
                            )
                            sale_id += 1

    machine_ids = [f"VM-{i:04d}" for i in range(1, 31)]
    event_id = 1
    for m in machine_ids:
        market = rng.choice(_MARKETS)
        lob = rng.choice(_LOBS)
        last_service = today - timedelta(days=rng.randint(0, 100))
        for _ in range(rng.randint(2, 6)):
            cur.execute(
                """INSERT INTO service_events
                   (machine_id, market_area, lob, service_date)
                   VALUES (?, ?, ?, ?)""",
                (m, market, lob, last_service.isoformat()),
            )
            last_service -= timedelta(days=rng.randint(10, 30))
            event_id += 1

    conn.commit()


def get_seeded_connection():
    conn = get_connection()
    _seed(conn)
    return conn


def execute_sql(conn, sql: str):
    """Run generated SQL and return rows as a list of dicts.

    In a real system this is also where you'd add safety checks
    (e.g. reject anything that isn't a SELECT) before execution.
    """
    if not sql.strip().lower().startswith("select"):
        raise ValueError("Only SELECT statements are allowed to execute.")
    cur = conn.cursor()
    cur.execute(sql)
    rows = [dict(r) for r in cur.fetchall()]
    return rows
