"""Explicit opt-in RAGAS 0.4 adapters; no implicit provider or embedding fallback."""
from __future__ import annotations

import asyncio
import math
import os
from importlib.metadata import version
from time import perf_counter


def judge_input(question, result, reference):
    if result.get("status") != "answered" or not result.get("supplied_passages"):
        return None
    return {"user_input": question, "response": result["answer"], "reference": reference,
            "retrieved_contexts": [row["text"] for row in result["supplied_passages"]]}


def make_adapters(client, embedder):
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from langchain_core.outputs import Generation, LLMResult
    from ragas.llms import BaseRagasLLM
    from ragas.embeddings import BaseRagasEmbeddings
    from ragas.run_config import RunConfig

    class ExistingClientJudge(BaseRagasLLM):
        def is_finished(self, response):
            return bool(response.generations) and all(g.text.strip() for group in response.generations for g in group)

        def generate_text(self, prompt, n=1, temperature=0.0, stop=None, callbacks=None):
            if type(n) is not int or not 1 <= n <= 3:
                raise ValueError("Judge completion count must be 1–3.")
            texts = [client.generate(prompt.to_string(), system_prompt="Follow the evaluation prompt and return only its requested JSON structure.",
                                     temperature=0.0, max_tokens=2048) for _ in range(n)]
            return LLMResult(generations=[[Generation(text=text) for text in texts]])

        async def agenerate_text(self, prompt, n=1, temperature=0.0, stop=None, callbacks=None):
            return await asyncio.to_thread(self.generate_text, prompt, n, temperature, stop, callbacks)

    class ExistingEmbeddingJudge(BaseRagasEmbeddings):
        def embed_documents(self, texts):
            return embedder.embed_documents(texts)

        def embed_query(self, text):
            return embedder.embed_query(text)

        async def aembed_documents(self, texts):
            return await asyncio.to_thread(self.embed_documents, texts)

        async def aembed_query(self, text):
            return await asyncio.to_thread(self.embed_query, text)

    config = RunConfig(timeout=60, max_retries=1, max_workers=1)
    return ExistingClientJudge(run_config=config), ExistingEmbeddingJudge()


class RagasJudge:
    def __init__(self, client, embedder, max_samples=5):
        if type(max_samples) is not int or not 1 <= max_samples <= 50:
            raise ValueError("Judge sample limit must be 1–50.")
        self.client, self.embedder = client, embedder
        self.metrics = None
        self.max_samples, self.used_samples = max_samples, 0

    def load(self):
        if self.metrics is not None:
            return
        llm, embeddings = make_adapters(self.client, self.embedder)
        # This version-bound API supports custom BaseRagasLLM/Embeddings adapters.
        from ragas.metrics import Faithfulness, ResponseRelevancy
        self.metrics = [Faithfulness(llm=llm, max_retries=1), ResponseRelevancy(llm=llm, embeddings=embeddings, strictness=1)]

    def score(self, question, result, reference):
        data = judge_input(question, result, reference)
        if data is None:
            return {"status": "skipped", "reason": f"Not an answered sample with supplied context: {result.get('status')}", "metrics": {}}
        if not self.client.is_configured():
            return {"status": "configuration_error", "reason": "Judge API is not configured; no judge calls made.", "metrics": {}}
        if self.used_samples >= self.max_samples:
            return {"status": "skipped", "reason": "Explicit judge sample cap reached.", "metrics": {}}
        self.used_samples += 1
        try:
            self.load()
            from ragas import SingleTurnSample
            sample = SingleTurnSample(**data)
            embedding_settings = self.embedder.settings()
        except Exception:
            return {"status": "failed", "reason": "RAGAS dependency, adapter or input initialization failed.", "metrics": {}}
        output = {"status": "complete", "metrics": {}, "ragas_version": version("ragas"),
                  "judge_model": self.client.model, "settings": {"answer_relevancy_strictness": 1, "max_retries": 1, "timeout_seconds": 60},
                  "embedding": embedding_settings, "input_mapping": "final answer + exact supplied_passages text + question + curated reference"}
        for metric in self.metrics:
            started = perf_counter()
            try:
                value = float(asyncio.run(metric.single_turn_ascore(sample, timeout=60)))
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("Metric is nonfinite or outside its supported range.")
                output["metrics"][metric.name] = {"status": "complete", "score": value, "seconds": perf_counter() - started}
            except Exception:
                output["status"] = "partial_failure"
                output["metrics"][metric.name] = {"status": "failed", "score": None, "seconds": perf_counter() - started}
        return output
