"""
chains.py
---------
This is the orchestration layer — where LangChain actually earns its
keep. Instead of hand-writing "call retriever, then format a prompt, then
call the LLM, then parse the result" as one long function, we express each
step as a small, swappable, testable unit and compose them with
LangChain's `|` (pipe) operator, which is the modern "LCEL" style
(LangChain Expression Language).

The two chains here map directly onto stages 4 and 7 of the architecture
diagram:
    text_to_sql_chain : question -> SQL
    sql_to_text_chain : result rows -> natural language answer
"""

from __future__ import annotations
import json

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from retrieval import Retriever
from llm import BaseLLM


TEXT_TO_SQL_PROMPT = PromptTemplate.from_template(
    """You are a SQL analyst for a vending machine company.

Relevant schema and business context:
{context}

A very similar question has already been solved. Adapt this pattern to the
new question if needed.

REFERENCE_QUESTION: {reference_question}
REFERENCE_SQL:{reference_sql}

Now answer this question with a single SELECT statement:
QUESTION: {question}
SQL:"""
)

SQL_TO_TEXT_PROMPT = PromptTemplate.from_template(
    """The user asked: {question}

The query returned these rows:
RESULT_ROWS:{result_rows_json}

Summarize this result for the user in one or two plain-language sentences."""
)


def build_text_to_sql_chain(retriever: Retriever, llm: BaseLLM):
    """Returns a Runnable: {"question": str} -> sql string."""

    def _retrieve_and_format(inputs: dict) -> dict:
        question = inputs["question"]
        best_doc, _score = retriever.best_few_shot_match(question)
        context_docs = retriever.retrieve(question, top_k=3)
        context_text = "\n".join(f"- {d['text']}" for d in context_docs if d["kind"] != "few_shot")
        prompt = TEXT_TO_SQL_PROMPT.format(
            context=context_text or "(no additional schema context matched)",
            reference_question=best_doc["sample_question"] if best_doc else "",
            reference_sql=best_doc["sql"] if best_doc else "",
            question=question,
        )
        return {"prompt": prompt}

    def _call_llm(inputs: dict) -> str:
        return llm.invoke(inputs["prompt"]).strip()

    return RunnableLambda(_retrieve_and_format) | RunnableLambda(_call_llm)


def build_sql_to_text_chain(llm: BaseLLM):
    """Returns a Runnable: {"question": str, "rows": list[dict]} -> answer string."""

    def _format_prompt(inputs: dict) -> dict:
        prompt = SQL_TO_TEXT_PROMPT.format(
            question=inputs["question"],
            result_rows_json=json.dumps(inputs["rows"]),
        )
        return {"prompt": prompt}

    def _call_llm(inputs: dict) -> str:
        return llm.invoke(inputs["prompt"]).strip()

    return RunnableLambda(_format_prompt) | RunnableLambda(_call_llm)
