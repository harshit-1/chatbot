# Vending Insights Chatbot — reference implementation

A runnable, from-scratch implementation of the RAG + text-to-SQL chatbot
architecture, built to make the concepts concrete rather than abstract.
It answers the same 4 question types the real Compass POC supported, over
a small synthetic vending-machine dataset.

## How to run it

```bash
pip install streamlit langchain-core pandas
streamlit run app.py
```

Or, to see every stage printed to the console without a browser:

```bash
python3 test_pipeline.py
```

## File-by-file map to the architecture

| File | Architecture stage | What it does |
|---|---|---|
| `db.py` | (data layer) | In-memory SQLite database + seed data standing in for the real warehouse |
| `knowledge_base.py` | RAG source material | Schema descriptions, business term definitions, few-shot (question → SQL) examples |
| `retrieval.py` | Stage 3 (retrieval) | Finds the most relevant knowledge-base entries for a question, using bag-of-words cosine similarity as a stand-in for real embeddings |
| `guardrail.py` | Stage 2 (guardrail) | Uses retrieval's confidence score to decide in-scope vs. out-of-scope |
| `llm.py` | the model layer | `BaseLLM` interface with two implementations: `MockLLM` (runs locally, no API keys) and `BedrockLLM` (the real thing — shown for reference) |
| `chains.py` | Stage 4 + Stage 7 | LangChain orchestration: `text_to_sql_chain` and `sql_to_text_chain`, built with LCEL (`RunnableLambda` + `|`) |
| `visualize.py` | Stage 6 | Turns result rows into a chartable DataFrame (mechanical, not LLM-driven) |
| `app.py` | Stages 1 & 5 (UI) | Streamlit front end wiring every stage together, with the progress-indicator UX (retrieving data / generating query / creating visualization) |
| `test_pipeline.py` | — | Runs the pipeline end-to-end from the CLI for debugging/learning |

## The one deliberate simplification: MockLLM

Instead of calling a real model, `MockLLM` reuses the retrieved few-shot
example's SQL directly, and turns result rows into a sentence with simple
string formatting. This isn't cheating on the concept — it's what a real
LLM effectively does when given a near-identical worked example in
context, minus the model's ability to generalize to genuinely novel
phrasing. The `BaseLLM` interface is the real point: swap `MockLLM` for
`BedrockLLM` in `app.py` and nothing else in the codebase changes, because
every other module only depends on `.invoke(prompt) -> str`. That's the
same seam that made testing "a host of LLMs" cheap in the real project.

## A real limitation this exposed (worth knowing for interviews)

While tuning the guardrail threshold, a question like "What is the
weather like today" initially scored *above* the scope threshold — not
because it was topically related, but because it shared generic words
("what", "is", "the") with the few-shot examples. This is a textbook
weakness of bag-of-words / naive similarity retrieval: it measures word
overlap, not meaning. Real embedding models (which is what Bedrock would
provide) are much more robust to this because they encode semantic
similarity, not just shared vocabulary — but even then, production
systems often pair a similarity-based pre-filter with an LLM-based
classifier as a second opinion, precisely because no single technique is
airtight on its own. This is a legitimate, specific thing you can say if
asked "what are the limitations of this kind of guardrail."

## Extending this

- Swap `MockLLM` for `BedrockLLM` in `app.py` to use real models (needs
  AWS credentials with Bedrock access).
- Swap `Retriever`'s bag-of-words vectors for real embeddings (e.g.
  Bedrock Titan Embeddings) + a vector store (FAISS/OpenSearch) — the
  `retrieve()` and `best_few_shot_match()` method signatures don't need
  to change.
- Add an LLM-based scope classifier in `guardrail.py` as a second opinion
  alongside the similarity threshold.
