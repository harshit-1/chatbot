"""
app.py
------
Streamlit front end. This is Stage 1 and Stage 5 of the architecture
diagram (asks the question, shows the answer) — everything in between is
delegated to the other modules, which is exactly how you'd want a real
codebase organized: the UI file should be "thin" and mostly just call
into the pipeline.

Run with:  streamlit run app.py
"""

import streamlit as st

from db import get_seeded_connection, execute_sql
from retrieval import Retriever
from guardrail import check_scope
from chains import build_text_to_sql_chain, build_sql_to_text_chain
from llm import MockLLM
from visualize import rows_to_chart_df

st.set_page_config(page_title="Compass Sample Project", layout="centered")
st.title("Vending Insights Chatbot")
st.caption(
    "Ask about top products, top items in a category, top categories, "
    "or days between service."
)


@st.cache_resource
def get_pipeline():
    conn = get_seeded_connection()
    retriever = Retriever()
    sql_llm = MockLLM(mode="sql")
    text_llm = MockLLM(mode="text")
    # --- Swap point -----------------------------------------------------
    # To use real Amazon Bedrock models instead of the mock, replace the
    # two lines above with:
    #   sql_llm = BedrockLLM(model_id="...")
    #   text_llm = BedrockLLM(model_id="...")
    # Nothing else in this file changes, because chains.py only depends
    # on the BaseLLM.invoke() interface.
    # ---------------------------------------------------------------------
    text_to_sql_chain = build_text_to_sql_chain(retriever, sql_llm)
    sql_to_text_chain = build_sql_to_text_chain(text_llm)
    return conn, retriever, text_to_sql_chain, sql_to_text_chain


conn, retriever, text_to_sql_chain, sql_to_text_chain = get_pipeline()

question = st.text_input(
    "Your question",
    placeholder="What are the top performing products in West Coast in Snacks & Beverages in the last 3 months",
)

if st.button("Ask") and question.strip():
    progress = st.empty()

    # Stage 2: guardrail
    progress.info("Checking scope...")
    guard_result = check_scope(question, retriever)

    if not guard_result.in_scope:
        progress.empty()
        st.warning(guard_result.message)
    else:
        # Stage 3/4: retrieval + text-to-SQL generation (LangChain)
        progress.info("Retrieving context and generating query...")
        sql = text_to_sql_chain.invoke({"question": question})

        with st.expander("Generated SQL"):
            st.code(sql, language="sql")

        # Stage 5: execution
        progress.info("Retrieving data...")
        try:
            rows = execute_sql(conn, sql)
        except Exception as e:
            progress.empty()
            st.error(f"That query didn't run cleanly: {e}")
            st.stop()

        # Stage 6: visualization
        progress.info("Creating visualization...")
        chart_df = rows_to_chart_df(rows)

        # Stage 7: SQL-to-text
        progress.info("Generating answer...")
        answer = sql_to_text_chain.invoke({"question": question, "rows": rows})

        progress.empty()
        st.success(answer)
        if chart_df is not None:
            st.bar_chart(chart_df)
        with st.expander("Raw result rows"):
            st.dataframe(rows)
