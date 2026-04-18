from __future__ import annotations

from typing import List

from tools.gemini_client import GeminiClient


class PlannerAgent:
    def __init__(self, gemini_client: GeminiClient) -> None:
        self.gemini = gemini_client

    def plan(self, topic: str) -> List[str]:
        prompt = f"""
You are a research planner.
Topic: {topic}

Task:
1) Identify scope and intent.
2) Produce 5 to 10 non-overlapping, specific, and necessary sub-questions.

Output JSON format:
{{
  "sub_questions": ["...", "..."]
}}
"""
        data = self.gemini.generate_json(prompt, default={"sub_questions": []})
        sub_questions = data.get("sub_questions", []) if isinstance(data, dict) else []
        cleaned = [q.strip() for q in sub_questions if isinstance(q, str) and q.strip()]
        return cleaned[:10]
