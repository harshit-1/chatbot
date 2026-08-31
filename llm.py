"""
llm.py
------
Abstraction over "whatever LLM we're currently pointing at". This is the
exact seam that let the real project test "a host of LLMs" cheaply:
everything downstream (chains.py) talks to `BaseLLM`'s interface, so
swapping the backend is a one-line change, not a pipeline rewrite.

Two implementations:
  - BedrockLLM   : what you'd use in production (needs AWS credentials +
                   boto3; shown here as a real, but inert-without-creds,
                   implementation so you can see the actual shape of the
                   call).
  - MockLLM      : a deterministic stand-in so this whole project runs
                   locally with no API keys, no network calls, no cost.
                   It fakes "reasoning" using the retrieved few-shot
                   example directly, since that's realistically what a
                   good model does anyway when given a near-identical
                   worked example.

Both implement the same `invoke(prompt: str) -> str` method, which is the
LangChain Runnable convention.
"""

from __future__ import annotations
import json


class BaseLLM:
    def invoke(self, prompt: str) -> str:
        raise NotImplementedError


class BedrockLLM(BaseLLM):
    """Real Bedrock-backed LLM. Requires `boto3` and valid AWS credentials
    with Bedrock access. This is what would actually run in the Compass
    project — included so you can see the real call shape, not just the
    idea of it.
    """

    def __init__(self, model_id: str = "anthropic.claude-3-sonnet-20240229-v1:0",
                 region_name: str = "us-east-1"):
        import boto3  # imported lazily so the mock path never needs boto3 installed
        self.model_id = model_id
        self.client = boto3.client("bedrock-runtime", region_name=region_name)

    def invoke(self, prompt: str) -> str:
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 512,
            "messages": [{"role": "user", "content": prompt}],
        })
        response = self.client.invoke_model(modelId=self.model_id, body=body)
        payload = json.loads(response["body"].read())
        return payload["content"][0]["text"]


class MockLLM(BaseLLM):
    """Deterministic stand-in for local development and this walkthrough.

    mode="sql"  -> returns SQL, using the best-matching few-shot example's
                   query as a template (this mirrors what a real LLM does
                   well: adapt a near-identical worked example).
    mode="text" -> turns a list of result rows into a plain sentence.
    """

    def __init__(self, mode: str):
        self.mode = mode

    def invoke(self, prompt: str) -> str:
        if self.mode == "sql":
            return self._generate_sql(prompt)
        return self._generate_text(prompt)

    def _generate_sql(self, prompt: str) -> str:
        # The prompt embeds the retrieved few-shot SQL after "REFERENCE_SQL:"
        # and before the next blank line — a real LLM would adapt this
        # example to the new question; here we just reuse it directly as a
        # stand-in, since our seeded example set already matches the
        # supported question types closely.
        start_marker = "REFERENCE_SQL:"
        end_marker = "\n\nNow answer"
        start = prompt.find(start_marker)
        if start == -1:
            raise ValueError("MockLLM(sql) expects a REFERENCE_SQL block in the prompt")
        start += len(start_marker)
        end = prompt.find(end_marker, start)
        sql = prompt[start:end if end != -1 else None]
        return sql.strip()

    def _generate_text(self, prompt: str) -> str:
        start_marker = "RESULT_ROWS:"
        end_marker = "\n\nSummarize"
        start = prompt.find(start_marker)
        if start == -1:
            rows_str = "[]"
        else:
            start += len(start_marker)
            end = prompt.find(end_marker, start)
            rows_str = prompt[start:end if end != -1 else None].strip()
        rows = json.loads(rows_str)
        if not rows:
            return "I didn't find any matching data for that question."
        first_key = list(rows[0].keys())[0]
        second_key = list(rows[0].keys())[1] if len(rows[0]) > 1 else None
        lines = []
        for r in rows[:5]:
            if second_key:
                lines.append(f"{r[first_key]}: {r[second_key]}")
            else:
                lines.append(str(r[first_key]))
        return "Here's what I found — " + "; ".join(lines) + "."
