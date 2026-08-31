"""
guardrail.py
------------
Runs BEFORE any SQL generation happens. Decides whether the incoming
question matches one of the supported question types closely enough to
proceed, or whether the system should refuse with "try again / out of
scope".

Two ways this is commonly implemented in real systems:
  (a) Retrieval-similarity threshold (what we do here) — reuse the same
      retriever that will later find few-shot examples; if the best match
      score is too low, nothing in the knowledge base is close enough to
      trust a generated answer.
  (b) LLM classifier — ask a cheap/fast LLM "which of these 5 categories
      does this question belong to, or none?" This is more robust to
      phrasing variety but costs an extra LLM call.

A real production system often uses BOTH: (a) as a fast, free pre-filter,
and (b) as a fallback when (a) is ambiguous.
"""

from dataclasses import dataclass

from retrieval import Retriever

MIN_CONFIDENCE = 0.2  # tuned threshold; too high = false "out of scope"
                       # for legitimate rephrased questions, too low = lets
                       # unsupported questions slip through as if in scope.
                       # Short questions ("what are the top categories")
                       # naturally score lower than longer ones just because
                       # they share fewer words with the few-shot example —
                       # this is a real limitation of bag-of-words similarity,
                       # which is exactly why production systems often pair
                       # this kind of pre-filter with an LLM classifier as a
                       # second opinion rather than relying on a single
                       # threshold (see the note in this file's docstring).


@dataclass
class GuardrailResult:
    in_scope: bool
    matched_question_type: str | None
    confidence: float
    message: str | None = None


def check_scope(question: str, retriever: Retriever) -> GuardrailResult:
    best_doc, score = retriever.best_few_shot_match(question)

    if best_doc is None or score < MIN_CONFIDENCE:
        return GuardrailResult(
            in_scope=False,
            matched_question_type=None,
            confidence=score,
            message=(
                "I can only answer questions about top products, top items "
                "in a category, top categories, or days between service. "
                "Could you rephrase, or try one of those?"
            ),
        )

    return GuardrailResult(
        in_scope=True,
        matched_question_type=best_doc["question_type"],
        confidence=score,
    )
