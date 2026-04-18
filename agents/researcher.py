from __future__ import annotations

from typing import Any, Dict, List

from tools.gemini_client import GeminiClient
from tools.rag import RAGStore
from tools.web_search import WebSearchTool
from utils.helpers import dedupe_keep_order


class ResearchAgent:
    def __init__(self, gemini_client: GeminiClient, web_search: WebSearchTool, rag_store: RAGStore) -> None:
        self.gemini = gemini_client
        self.web_search = web_search
        self.rag = rag_store

    def research(self, topic: str, sub_question: str, top_k_web: int = 5, top_k_rag: int = 4) -> Dict[str, Any]:
        web_results = self.web_search.search(f"{topic} - {sub_question}", max_results=top_k_web)
        rag_results = self.rag.retrieve(sub_question, top_k=top_k_rag)

        web_context = "\n".join(
            [f"- {item['title']} | {item['url']} | {item['snippet']}" for item in web_results]
        )
        rag_context = "\n".join([f"- {item['source']}: {item['text']}" for item in rag_results])

        prompt = f"""
You are a careful research analyst.
Topic: {topic}
Sub-question: {sub_question}

Web Evidence:
{web_context if web_context else "No web evidence found."}

RAG Evidence:
{rag_context if rag_context else "No RAG evidence found."}

Instructions:
- Use only provided evidence and clearly mark uncertainty.
- If evidence is weak or missing, say "Insufficient data".
- Return concise but informative answer.
- Provide explicit source list.

Output JSON:
{{
  "answer": "...",
  "key_facts": ["..."],
  "sources": ["..."]
}}
"""

        data = self.gemini.generate_json(
            prompt,
            default={"answer": "Insufficient data", "key_facts": [], "sources": []},
        )

        answer = "Insufficient data"
        key_facts: List[str] = []
        model_sources: List[str] = []

        if isinstance(data, dict):
            answer = str(data.get("answer", "Insufficient data")).strip() or "Insufficient data"
            key_facts = [x for x in data.get("key_facts", []) if isinstance(x, str)]
            model_sources = [x for x in data.get("sources", []) if isinstance(x, str)]

        harvested_web_sources = [item["url"] for item in web_results if item.get("url")]
        harvested_rag_sources = [item["source"] for item in rag_results if item.get("source")]
        sources = dedupe_keep_order(model_sources + harvested_web_sources + harvested_rag_sources)

        return {
            "question": sub_question,
            "answer": answer,
            "key_facts": key_facts,
            "sources": sources,
            "web_results": web_results,
            "rag_results": rag_results,
        }
