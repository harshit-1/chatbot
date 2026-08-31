"""
knowledge_base.py
------------------
This is the "RAG knowledge base" — everything the retriever pulls from.
It is NOT documents in the classic RAG sense (no PDFs). It is three kinds
of grounding material specific to text-to-SQL:

  1. SCHEMA_DOCS      - plain-English descriptions of tables/columns
  2. BUSINESS_TERMS    - definitions of fuzzy business language
  3. FEW_SHOT_EXAMPLES - (question, sql) pairs, one family per supported
                          question type

In the real project this would live in something like Bedrock Knowledge
Bases or a vector store (OpenSearch/FAISS) with embeddings. Here we keep
the *content* realistic but store it as plain Python data so the retrieval
logic (in retrieval.py) is easy to read and swap out later.
"""

SCHEMA_DOCS = [
    {
        "id": "schema_sales",
        "text": (
            "Table sales: one row per item sold per day. Columns: "
            "sale_date (date), market_area (region name, e.g. 'Northeast'), "
            "lob (line of business, e.g. 'Snacks & Beverages'), "
            "product_category (e.g. 'Chips', 'Soda'), "
            "item_name (specific SKU, e.g. 'BBQ Chips'), "
            "units_sold (integer), revenue (dollars)."
        ),
    },
    {
        "id": "schema_service_events",
        "text": (
            "Table service_events: one row per time a vending machine was "
            "restocked/serviced. Columns: machine_id, market_area, lob, "
            "service_date. Days between service for a machine is the "
            "difference between consecutive service_date values."
        ),
    },
]

BUSINESS_TERMS = [
    {
        "id": "term_lob",
        "text": (
            "LOB (line of business) groups related product categories, e.g. "
            "'Snacks & Beverages', 'Fresh Food', 'Office Coffee Service'."
        ),
    },
    {
        "id": "term_top_performing",
        "text": (
            "'Top performing' products/items/categories means ranked by "
            "total revenue unless the user specifies units sold instead."
        ),
    },
    {
        "id": "term_market_area",
        "text": (
            "Market area refers to the region column market_area, e.g. "
            "'Northeast', 'Midwest', 'West Coast', 'Southeast'."
        ),
    },
]

# One or more worked examples per supported question type. These are what
# actually get stuffed into the prompt as few-shot examples once retrieved.
FEW_SHOT_EXAMPLES = [
    {
        "id": "q1_top_products_market_lob",
        "question_type": "top_products_by_market_lob",
        "sample_question": "What are the top performing products in West Coast in Snacks & Beverages in the last 3 months",
        "sql": (
            "SELECT item_name, SUM(revenue) AS total_revenue "
            "FROM sales "
            "WHERE market_area = 'West Coast' "
            "AND lob = 'Snacks & Beverages' "
            "AND sale_date >= date('now', '-3 months') "
            "GROUP BY item_name "
            "ORDER BY total_revenue DESC "
            "LIMIT 10"
        ),
    },
    {
        "id": "q2_top_items_in_category",
        "question_type": "top_items_in_category",
        "sample_question": "What are the top items sold within the Chips category",
        "sql": (
            "SELECT item_name, SUM(units_sold) AS total_units "
            "FROM sales "
            "WHERE product_category = 'Chips' "
            "GROUP BY item_name "
            "ORDER BY total_units DESC "
            "LIMIT 10"
        ),
    },
    {
        "id": "q3_top_categories",
        "question_type": "top_categories",
        "sample_question": "What are the top categories overall",
        "sql": (
            "SELECT product_category, SUM(revenue) AS total_revenue "
            "FROM sales "
            "GROUP BY product_category "
            "ORDER BY total_revenue DESC "
            "LIMIT 10"
        ),
    },
    {
        "id": "q4_days_between_service",
        "question_type": "days_between_service",
        "sample_question": "What is the average number of days between service for each machine",
        "sql": (
            "SELECT machine_id, "
            "AVG(julianday(next_service) - julianday(service_date)) AS avg_days_between_service "
            "FROM ("
            "  SELECT machine_id, service_date, "
            "  LEAD(service_date) OVER (PARTITION BY machine_id ORDER BY service_date) AS next_service "
            "  FROM service_events"
            ") sub "
            "WHERE next_service IS NOT NULL "
            "GROUP BY machine_id"
        ),
    },
]


def all_documents():
    """Flatten everything into a single list of {id, text, kind} for retrieval."""
    docs = []
    for d in SCHEMA_DOCS:
        docs.append({"id": d["id"], "text": d["text"], "kind": "schema"})
    for d in BUSINESS_TERMS:
        docs.append({"id": d["id"], "text": d["text"], "kind": "term"})
    for d in FEW_SHOT_EXAMPLES:
        docs.append({
            "id": d["id"],
            "text": f"{d['sample_question']} -> {d['sql']}",
            "kind": "few_shot",
            "question_type": d["question_type"],
            "sql": d["sql"],
            "sample_question": d["sample_question"],
        })
    return docs
