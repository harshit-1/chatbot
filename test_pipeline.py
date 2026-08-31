"""
test_pipeline.py
-----------------
Runs the pipeline end-to-end from the command line, bypassing Streamlit,
so you can see exactly what happens at each stage without needing a
browser. Good for stepping through with a debugger too.
"""

from db import get_seeded_connection, execute_sql
from retrieval import Retriever
from guardrail import check_scope
from chains import build_text_to_sql_chain, build_sql_to_text_chain
from llm import MockLLM

QUESTIONS = [
    "What are the top performing products in West Coast in Snacks & Beverages in the last 3 months",
    "What are the top items sold in the Chips category",
    "What are the top categories",
    "What is the average number of days between service for each machine",
    "What is the weather like today",  # should be rejected by guardrail
]

if __name__ == "__main__":
    conn = get_seeded_connection()
    retriever = Retriever()
    sql_chain = build_text_to_sql_chain(retriever, MockLLM(mode="sql"))
    text_chain = build_sql_to_text_chain(MockLLM(mode="text"))

    for q in QUESTIONS:
        print("=" * 80)
        print(f"QUESTION: {q}")

        guard = check_scope(q, retriever)
        print(f"GUARDRAIL: in_scope={guard.in_scope} confidence={guard.confidence:.3f}")

        if not guard.in_scope:
            print(f"RESPONSE: {guard.message}")
            continue

        sql = sql_chain.invoke({"question": q})
        print(f"GENERATED SQL:\n{sql}")

        rows = execute_sql(conn, sql)
        print(f"ROW COUNT: {len(rows)}")
        if rows:
            print(f"SAMPLE ROW: {rows[0]}")

        answer = text_chain.invoke({"question": q, "rows": rows})
        print(f"ANSWER: {answer}")
